# pso_local.py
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
    """
    本地个性化 PSO 优化器
    用于在客户端搜索全连接层的最优全局/本地融合比例 alpha
    """

    def __init__(self, lambda_penalty=LAMBDA_PENALTY):
        self.w = 0.5
        self.c1 = 1.0
        self.c2 = 1.0
        self.c3 = 1.0
        self.lambda_penalty = lambda_penalty
        self.fc_info = None
        self.total_params = None

    def _init_fc_info(self, model):
        """懒初始化：提取全连接层的键名、形状和参数量"""
        fc_keys = sorted([k for k in model.state_dict() if k.startswith('fc')])
        self.fc_info = []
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
                'position': pos,
                'velocity': np.zeros_like(pos),
                'best_pos': pos.copy(),
                'best_score': np.inf
            })
        return particles

    def _random_fixed_subset(self, dataset, num_samples):
        """从 dataset 中随机采样 num_samples 个样本，返回带 safe_collate 的 DataLoader"""
        total_size = len(dataset)
        num_samples = min(num_samples, total_size)
        indices = torch.randperm(total_size)[:num_samples].tolist()
        subset = Subset(dataset, indices)
        # ✅ 直接返回 DataLoader，避免调用方忘记包装
        return DataLoader(subset, batch_size=64,
                          shuffle=False, collate_fn=safe_collate)

    def apply_alpha(self, model, global_model, local_state, alpha_vector):
        """将 alpha_vector 混合本地与全局 fc 参数写入 model"""
        start = 0
        with torch.no_grad():
            for key, shape, numel in self.fc_info:
                end = start + numel
                alpha_part = alpha_vector[start:end].reshape(shape)
                local_param = local_state[key]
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
        运行 PSO 搜索最优融合比例
        返回: best_alpha_vector (np.ndarray)
        """
        if penalty_weight is None:
            penalty_weight = self.lambda_penalty

        if self.fc_info is None:
            self._init_fc_info(model)

        if client_history_alpha is None:
            client_history_alpha = np.full(self.total_params, 0.5)

        particles = self._initialize_particles()
        sample_size = 64

        for _ in range(PSO_ITERATIONS):
            for p in particles:
                self.apply_alpha(model, global_model, local_state, p['position'])
                # ✅ _random_fixed_subset 直接返回 DataLoader
                local_loader = self._random_fixed_subset(train_data, sample_size)
                accuracy = evaluate(model, local_loader)

                penalty = 0.0
                for key, _, _ in self.fc_info:
                    penalty += torch.norm(
                        model.state_dict()[key].cpu() - global_model[key].cpu()
                    ) ** 2
                fitness = -accuracy + penalty_weight * penalty.item()

                if fitness < p['best_score']:
                    p['best_score'] = fitness
                    p['best_pos'] = p['position'].copy()

            global_best = min(particles, key=lambda x: x['best_score'])

            for p in particles:
                r1, r2, r3 = np.random.random(3)
                p['velocity'] = (
                    self.w * p['velocity']
                    + self.c1 * r1 * (p['best_pos'] - p['position'])
                    + self.c2 * r2 * (global_best['best_pos'] - p['position'])
                    + self.c3 * r3 * (client_history_alpha - p['position'])
                )
                p['position'] = np.clip(p['position'] + p['velocity'], 0, 1)

        return global_best['best_pos']
