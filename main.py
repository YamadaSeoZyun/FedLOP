# main.py
import numpy as np
import torch
from config import CLIENTS, ROUNDS, LAMBDA_PENALTY, ALPHA
from data import prepare_data
from client import Client
from server import Server
from utils import evaluate


def main():
    # ---- 数据准备 ----
    client_train_test, test_dataset = prepare_data(alpha=ALPHA)
    val_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=100, shuffle=False)

    # ---- 初始化服务器与客户端 ----
    server = Server()
    clients = [Client(train_data, local_test)
               for train_data, local_test in client_train_test]

    # ---- 联邦训练主循环 ----
    for round_idx in range(ROUNDS):
        print(f"\n{'='*50}")
        print(f"  Round {round_idx + 1} / {ROUNDS}")
        print(f"{'='*50}")

        global_params = server.get_global_model()
        penalty_weight = LAMBDA_PENALTY * (1 - round_idx / ROUNDS)
        print(f"  Penalty weight: {penalty_weight:.4f}")

        # 随机选取 80% 客户端参与本轮训练
        selected_indices = np.random.choice(
            range(CLIENTS), size=int(0.8 * CLIENTS), replace=False)

        selected_params = []
        all_best_accs = []

        for i, client in enumerate(clients):
            if i in selected_indices:
                print(f"\n  [Client {i}] Training...")
                params, p_acc = client.local_train(global_params, penalty_weight)
                selected_params.append(params)
            else:
                print(f"  [Client {i}] Skipped this round.")
            all_best_accs.append(client.best_accuracy)

        avg_personalized_acc = np.mean(all_best_accs)
        print(f"\n  Avg personalized accuracy (all clients): "
              f"{avg_personalized_acc * 100:.2f}%")

        # 服务器聚合
        if selected_params:
            server.aggregate(selected_params, val_loader)
        else:
            print("  No clients participated. Skipping aggregation.")

        global_acc = evaluate(server.global_model, val_loader)
        print(f"  Global Model Accuracy: {global_acc * 100:.2f}%")


if __name__ == "__main__":
    main()
