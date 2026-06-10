# server.py
import numpy as np
import torch
from pyswarm import pso
from config import (PSO_SWARM_SIZE, PSO_MAXITER, LAMBDA_PENALTY)
from models import cnn_cifar10
from utils import evaluate, extract_features, make_loader


def softmax_normalize(weights):
    """
    对权重进行 softmax 归一化，确保：
      1. 所有权重严格为正
      2. 权重之和严格等于 1
    比 L1 归一化更平滑，避免极端权重主导聚合。
    """
    e = np.exp(weights - weights.max())  # 数值稳定
    return e / e.sum()


class Server:
    """
    联邦服务器
    - 非 fc 层：PSO 搜索最优加权聚合权重
      适应度函数：f(x) = Σ_i wi²·Ai + Σ_{i≠k} wi·wk·Bi,k − λ||x||²₂
      其中 wi 为经过 softmax 归一化后的权重
    - fc 层：FedAvg 简单平均聚合
    """

    def __init__(self):
        self.global_model = cnn_cifar10()

    def get_global_model(self):
        return {k: v.detach().clone()
                for k, v in self.global_model.state_dict().items()}

    def _extract_client_features(self, client_params, fc_keys, non_fc_keys, val_loader):
        """
        为每个客户端模型提取验证集上的卷积特征矩阵。
        返回: List[np.ndarray]，每个元素形状为 (N_samples, D)
        """
        client_features = []
        for params in client_params:
            # 临时加载该客户端的非 fc 层参数到全局模型，fc 层保持全局不变
            temp_state = {
                **params,
                **{k: v for k, v in self.global_model.state_dict().items()
                   if k in fc_keys}
            }
            self.global_model.load_state_dict(temp_state)
            self.global_model.eval()

            feats = []
            with torch.no_grad():
                for inputs, _ in val_loader:
                    if not isinstance(inputs, torch.Tensor):
                        inputs = torch.stack(inputs)
                    inputs = inputs.to(
                        next(self.global_model.parameters()).device)
                    f = extract_features(self.global_model, inputs)
                    feats.append(f.cpu().numpy())
            client_features.append(np.concatenate(feats, axis=0))  # (N, D)
        return client_features

    def _compute_A_and_B(self, client_features):
        """
        计算每个客户端的 Ai 和客户端对之间的 Bi,k。

        Ai   = (1/D) * Σ_j Var(f_{i,j})           # 客户端 i 的特征方差均值
        Bi,k = (1/D) * Σ_j Cov(f_{i,j}, f_{k,j})  # 客户端 i,k 的特征协方差均值

        参数:
            client_features: List[np.ndarray], 每个元素形状 (N_samples, D)
        返回:
            A: np.ndarray, 形状 (N,)
            B: np.ndarray, 形状 (N, N)，对角线为 0（i=k 项不参与 term2 求和）
        """
        N = len(client_features)

        A = np.zeros(N)
        B = np.zeros((N, N))

        for i in range(N):
            # Ai = 各特征维度方差的均值
            A[i] = np.var(client_features[i], axis=0, ddof=0).mean()

        for i in range(N):
            for k in range(N):
                if i != k:
                    # Bi,k = 各特征维度上 fi 与 fk 逐样本协方差的均值
                    fi_centered = (client_features[i]
                                   - client_features[i].mean(axis=0))
                    fk_centered = (client_features[k]
                                   - client_features[k].mean(axis=0))
                    cov_per_dim = np.mean(fi_centered * fk_centered, axis=0)
                    B[i, k] = cov_per_dim.mean()

        return A, B

    def aggregate(self, client_params, val_loader):
        """
        执行一轮服务器端聚合：
          1. fc 层使用 FedAvg 简单平均
          2. 非 fc 层使用 PSO 搜索最优 softmax 归一化权重进行加权聚合
        """
        num_selected = len(client_params)
        fc_keys     = [k for k in client_params[0] if k.startswith("fc")]
        non_fc_keys = [k for k in client_params[0] if not k.startswith("fc")]

        # ── fc 层：FedAvg 简单平均 ──────────────────────────────────────────
        fedavg_fc = {
            key: sum(client_params[i][key]
                     for i in range(num_selected)) / num_selected
            for key in fc_keys
        }

        # ── 预计算特征矩阵、Ai 和 Bi,k（只做一次前向传播，避免重复计算）──
        print("  [Server] Extracting client features for PSO fitness...")
        client_features = self._extract_client_features(
            client_params, fc_keys, non_fc_keys, val_loader)
        A, B = self._compute_A_and_B(client_features)
        print(f"  [Server] A (per-client feature variance): {A.round(4)}")
        print(f"  [Server] B (cross-client covariance):\n{B.round(4)}")

        # ── PSO 适应度函数 ──────────────────────────────────────────────────
        def fitness_function(weights):
            """
            目标函数（PSO 求最小值，故返回 -f）：

              f(x) = Σ_i  wi² · Ai
                   + Σ_{i≠k} wi · wk · Bi,k
                   − λ · ||x||²₂

            其中 wi = softmax(x)_i，保证权重归一化且严格为正。
            λ 正则项施加在原始未归一化的 x 上，防止权重过度集中。
            """
            # Step 1：softmax 归一化，确保 Σ wi = 1 且 wi > 0
            norm_w = softmax_normalize(weights)  # shape: (N,)

            # Step 2：term1 = Σ_i wi² · Ai
            term1 = np.sum(norm_w ** 2 * A)

            # Step 3：term2 = Σ_{i≠k} wi · wk · Bi,k
            #   等价于 norm_w @ B @ norm_w（B 对角线为 0）
            term2 = float(norm_w @ B @ norm_w)

            # Step 4：正则项 λ · ||x||²₂（对原始搜索变量施加，防止极端解）
            term3 = LAMBDA_PENALTY * float(np.dot(weights, weights))

            f = term1 + term2 - term3
            return -f  # PSO 求最小，故取负

        # ── 运行 PSO ────────────────────────────────────────────────────────
        lb = [0.0] * num_selected
        ub = [1.0] * num_selected
        print("  [Server] Running PSO for optimal aggregation weights...")
        optimal_weights, best_fitness = pso(
            fitness_function, lb, ub,
            swarmsize=PSO_SWARM_SIZE,
            maxiter=PSO_MAXITER,
            debug=True
        )

        # ── 用最优权重（softmax 归一化后）聚合非 fc 层 ─────────────────────
        norm_w = softmax_normalize(optimal_weights)
        print(f"  [Server] Optimal normalized weights: {norm_w.round(4)}")
        print(f"  [Server] Best PSO fitness (raw): {-best_fitness:.6f}")

        aggregated_nonfc = {
            key: sum(norm_w[i] * client_params[i][key]
                     for i in range(num_selected))
            for key in non_fc_keys
        }

        # ── 更新全局模型 ────────────────────────────────────────────────────
        self.global_model.load_state_dict({**aggregated_nonfc, **fedavg_fc})
        print("  [Server] Global model updated successfully.")
