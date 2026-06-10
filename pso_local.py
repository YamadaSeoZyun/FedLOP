# pso_local.py
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from config import device, PSO_PARTICLES, PSO_ITERATIONS, LAMBDA_PENALTY
from utils import evaluate, make_loader


def safe_collate(batch):
    """自定义 collate_fn，确保 inputs 和 labels 始终为 Tensor"""
    inputs, labels = zip(*batch)
    if isinstance(inputs[0], torch.Tensor):
        inputs = torch.stack(inputs)
    else:
        inputs = torch.tensor(np.array(inputs), dtype=torch.float32)
    labels = torch.tensor(labels, dtype=torch.long)
    return inputs, labels


class PSOOptimizer:

    def __init__(self, lambda_penalty=LAMBDA_PENALTY):
        self.w_max = 0.9
        self.w_min = 0.4

        self.c1_max = 0.8
        self.c1_min = 0.4

        self.c2_min = 0.4
        self.c2_max = 0.8

        self.c3_min = 0.2
        self.c3_max = 0.4

        self.stagnation_epsilon = 1e-4
        self.stagnation_window  = 2
        self.delta_w            = 0.05
        self.lambda_penalty = lambda_penalty
        self.fc_info        = None
        self.total_params   = None


    def _adaptive_w_base(self, t):

        return self.w_max - (t / PSO_ITERATIONS) * (self.w_max - self.w_min)

    def _adaptive_c1(self, t):

        return self.c1_max - (t / PSO_ITERATIONS) * (self.c1_max - self.c1_min)

    def _adaptive_c2(self, t):

        return self.c2_min + (t / PSO_ITERATIONS) * (self.c2_max - self.c2_min)

    def _adaptive_c3(self, t):

        return self.c3_min + (t / PSO_ITERATIONS) * (self.c3_max - self.c3_min)

    def _compute_w(self, t, stagnation_count):

        w_base = self._adaptive_w_base(t)
        if stagnation_count >= self.stagnation_window:
            return min(self.w_max, w_base + self.delta_w)
        return w_base


    def _init_fc_info(self, model):
        """懒初始化：提取全连接层的键名、形状和参数量"""
        fc_keys = sorted([k for k in model.state_dict() if k.startswith('fc')])
        self.fc_info  = []
        total = 0
        for key in fc_keys:
            shape = model.state_dict()[key].shape
            numel = model.state_dict()[key].numel()
            self.fc_info.append((key, shape, numel))
            total += numel
        self.total_params = total

    def _initialize_particles(self):
        particles = []
        for _ in range(PSO_PARTICLES):
            pos = (np.ones(self.total_params)
                   if np.random.rand() < 0.5
                   else np.random.uniform(0, 1, self.total_params))
            particles.append({
                'position'  : pos,
                'velocity'  : np.zeros_like(pos),
                'best_pos'  : pos.copy(),
                'best_score': np.inf
            })
        return particles

    def _random_fixed_subset(self, dataset, num_samples):
        """从 dataset 中随机采样 num_samples 个样本，直接返回 DataLoader"""
        total_size  = len(dataset)
        num_samples = min(num_samples, total_size)
        indices     = torch.randperm(total_size)[:num_samples].tolist()
        subset      = Subset(dataset, indices)
        return DataLoader(subset, batch_size=64,
                          shuffle=False, collate_fn=safe_collate)

    # ------------------------------------------------------------------ #
    #  核心接口：apply_alpha & optimize
    # ------------------------------------------------------------------ #
    def apply_alpha(self, model, global_model, local_state, alpha_vector):
        """将 alpha_vector 混合本地与全局 fc 参数写入 model"""
        start = 0
        with torch.no_grad():
            for key, shape, numel in self.fc_info:
                end        = start + numel
                alpha_part = alpha_vector[start:end].reshape(shape)
                local_param  = local_state[key]
                alpha_tensor = torch.tensor(
                    alpha_part, dtype=global_model[key].dtype,
                    device=local_param.device)
                global_param = global_model[key].to(local_param.device)
                blended = (1 - alpha_tensor) * local_param + alpha_tensor * global_param
                model.state_dict()[key].copy_(blended)
                start = end

    def optimize(self, model, global_model, train_data,
                 local_state, client_history_alpha=None,
                 penalty_weight=None):
        """
        运行自适应 PSO 搜索最优融合比例（含停滞感知机制）

        参数:
          model               : 当前客户端模型
          global_model        : 全局模型参数字典
          train_data          : 本地训练集（Dataset）
          local_state         : 本地 fc 层参数快照
          client_history_alpha: 客户端历史最优 alpha（历史引导项 Hi）
          penalty_weight      : 惩罚项系数

        返回:
          best_alpha_vector (np.ndarray)
        """
        if penalty_weight is None:
            penalty_weight = self.lambda_penalty

        if self.fc_info is None:
            self._init_fc_info(model)

        if client_history_alpha is None:
            client_history_alpha = np.full(self.total_params, 0.5)

        particles = self._initialize_particles()
        sample_size = 64

        # 停滞检测状态
        prev_best_fitness = np.inf
        stagnation_count  = 0

        for t in range(PSO_ITERATIONS):
            # ---- Step 1: 计算当前迭代的自适应系数（公式1~4 + 公式6~7） ----
            w  = self._compute_w(t, stagnation_count)
            c1 = self._adaptive_c1(t)
            c2 = self._adaptive_c2(t)
            c3 = self._adaptive_c3(t)

            # ---- Step 2: 评估每个粒子的适应度 ----
            for p in particles:
                self.apply_alpha(model, global_model, local_state, p['position'])
                local_loader = self._random_fixed_subset(train_data, sample_size)
                accuracy     = evaluate(model, local_loader)

                penalty = 0.0
                for key, _, _ in self.fc_info:
                    penalty += torch.norm(
                        model.state_dict()[key].cpu() - global_model[key].cpu()
                    ) ** 2
                fitness = -accuracy + penalty_weight * penalty.item()

                if fitness < p['best_score']:
                    p['best_score'] = fitness
                    p['best_pos']   = p['position'].copy()

            # ---- Step 3: 更新全局最优 ----
            global_best          = min(particles, key=lambda x: x['best_score'])
            current_best_fitness = global_best['best_score']

            # ---- Step 4: 停滞检测（公式5） ----
            if abs(current_best_fitness - prev_best_fitness) < self.stagnation_epsilon:
                stagnation_count += 1
            else:
                stagnation_count = 0
            prev_best_fitness = current_best_fitness

            # ---- Step 5: 速度与位置更新（公式8） ----
            for p in particles:
                r1, r2, r3 = np.random.random(3)
                p['velocity'] = (
                    w  * p['velocity']
                    + c1 * r1 * (p['best_pos']           - p['position'])  # 认知项
                    + c2 * r2 * (global_best['best_pos']  - p['position'])  # 社会项
                    + c3 * r3 * (client_history_alpha     - p['position'])  # 历史引导项
                )
                p['position'] = np.clip(p['position'] + p['velocity'], 0, 1)

        return global_best['best_pos']

