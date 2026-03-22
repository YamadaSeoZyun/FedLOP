# server.py
import numpy as np
from pyswarm import pso
from config import (PSO_SWARM_SIZE, PSO_MAXITER,
                    AGG_WEIGHT_ACC, AGG_WEIGHT_VAR, VARIANCE_NORM_FACTOR)
from models import cnn_cifar10
from utils import evaluate, compute_feature_variance


class Server:
    """
    联邦服务器
    - 非 fc 层：PSO 搜索最优加权聚合权重（兼顾准确率与特征多样性）
    - fc 层：FedAvg 简单平均聚合
    """

    def __init__(self):
        self.global_model = cnn_cifar10()

    def get_global_model(self):
        return {k: v.detach().clone()
                for k, v in self.global_model.state_dict().items()}

    def aggregate(self, client_params, val_loader):
        num_selected = len(client_params)
        fc_keys = [k for k in client_params[0] if k.startswith("fc")]
        non_fc_keys = [k for k in client_params[0] if not k.startswith("fc")]

        # fc 层：FedAvg
        fedavg_fc = {
            key: sum(client_params[i][key] for i in range(num_selected)) / num_selected
            for key in fc_keys
        }

        # 非 fc 层：PSO 搜索最优聚合权重
        def fitness_function(weights):
            norm_w = (weights / weights.sum()
                      if weights.sum() > 0
                      else np.ones(num_selected) / num_selected)
            aggregated_nonfc = {
                key: sum(norm_w[i] * client_params[i][key]
                         for i in range(num_selected))
                for key in non_fc_keys
            }
            self.global_model.load_state_dict({**aggregated_nonfc, **fedavg_fc})
            accuracy = evaluate(self.global_model, val_loader)
            variance = compute_feature_variance(self.global_model, val_loader)
            norm_variance = variance / VARIANCE_NORM_FACTOR
            # 最小化负目标（PSO 求最小值）
            return -(AGG_WEIGHT_ACC * accuracy + AGG_WEIGHT_VAR * norm_variance)

        lb = [0.0] * num_selected
        ub = [1.0] * num_selected
        optimal_weights, _ = pso(
            fitness_function, lb, ub,
            swarmsize=PSO_SWARM_SIZE, maxiter=PSO_MAXITER, debug=True
        )

        norm_w = (optimal_weights / optimal_weights.sum()
                  if optimal_weights.sum() > 0
                  else np.ones(num_selected) / num_selected)
        aggregated_nonfc = {
            key: sum(norm_w[i] * client_params[i][key]
                     for i in range(num_selected))
            for key in non_fc_keys
        }
        self.global_model.load_state_dict({**aggregated_nonfc, **fedavg_fc})
