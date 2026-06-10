# client.py
import torch
import torch.optim as optim
import torch.nn as nn
import numpy as np
from config import device, BATCH_SIZE, LOCAL_EPOCHS, LAMBDA_PENALTY
from models import cnn_cifar10
from pso_local import PSOOptimizer
from utils import evaluate


class Client:
    """
    联邦学习客户端
    - 维护本地个性化模型
    - 使用 PSO 搜索最优全局/本地 fc 层融合比例
    - 保存历史最优模型状态
    """

    def __init__(self, train_data, local_test_data):
        self.train_data = train_data
        self.local_test_data = local_test_data
        self.model = cnn_cifar10()
        self.optimizer = optim.SGD(
            self.model.parameters(), lr=0.005, momentum=0.9)

        self.criterion = nn.CrossEntropyLoss()

        self.pso = PSOOptimizer(lambda_penalty=LAMBDA_PENALTY)

        # 历史最优状态
        self.best_model_state = None
        self.best_accuracy = 0.0
        self.best_alpha_vector = None

    def local_train(self, global_model, penalty_weight):
        """
        执行一轮本地训练：
        1. 同步卷积层参数（含 BN 层）
        2. PSO 搜索最优 fc 融合比例
        3. 本地 SGD 训练
        4. 与历史最优比较，选择最佳状态上传
        返回: (chosen_state, chosen_acc)
        """
        # Step 1: 同步非 fc 层参数（包含 BN 的 weight/bias/running_mean/running_var）
        model_state = self.model.state_dict()
        for key in model_state:
            if not key.startswith("fc"):
                model_state[key].copy_(global_model[key].to(device))
        self.model.load_state_dict(model_state)

        local_state = {
            k: v.clone()
            for k, v in self.model.state_dict().items()
            if k.startswith("fc")
        }

        # Step 2: PSO 搜索最优融合比例
        best_alpha = self.pso.optimize(
            self.model, global_model, self.train_data,
            local_state, self.best_alpha_vector, penalty_weight
        )
        print(f"  Best fusion alpha (mean): {best_alpha.mean():.4f}")
        self.pso.apply_alpha(self.model, global_model, local_state, best_alpha)

        pre_train_acc = evaluate(self.model, self.local_test_data)
        print(f"  Accuracy before local training: {pre_train_acc * 100:.2f}%")

        # Step 3: 本地 SGD 训练
        train_loader = torch.utils.data.DataLoader(
            self.train_data, batch_size=BATCH_SIZE, shuffle=True)
        self.model.train()
        for _ in range(LOCAL_EPOCHS):
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

        post_train_acc = evaluate(self.model, self.local_test_data)
        print(f"  Accuracy after local training:  {post_train_acc * 100:.2f}%")

        current_acc = max(pre_train_acc, post_train_acc)

        # Step 4: 与历史最优比较
        if self.best_accuracy is not None and (self.best_accuracy - current_acc) >= 0.05:
            chosen_acc = self.best_accuracy
            chosen_state = self.best_model_state
            chosen_alpha = self.best_alpha_vector
        else:
            chosen_acc = current_acc
            chosen_state = {k: v.detach().cpu()
                            for k, v in self.model.state_dict().items()}
            chosen_alpha = best_alpha.copy()
            if current_acc > self.best_accuracy:
                self.best_accuracy = current_acc
                self.best_model_state = chosen_state
                self.best_alpha_vector = chosen_alpha

        self.model.load_state_dict(
            {k: v.to(device) for k, v in chosen_state.items()})
        return chosen_state, chosen_acc
