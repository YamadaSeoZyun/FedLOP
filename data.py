# data.py
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from config import CLIENTS, ALPHA


def prepare_data(alpha=ALPHA):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010))
    ])

    full_train_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform)
    test_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform)

    def dirichlet_split(dataset, num_clients, alpha):
        labels = np.array([y for _, y in dataset])
        client_indices = [[] for _ in range(num_clients)]
        for class_id in range(10):
            class_indices = np.where(labels == class_id)[0]
            np.random.shuffle(class_indices)
            proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
            split_points = (np.cumsum(proportions) * len(class_indices)).astype(int)[:-1]
            splits = np.split(class_indices, split_points)
            for client_id in range(num_clients):
                client_indices[client_id].extend(splits[client_id].tolist())
        return [torch.utils.data.Subset(dataset, ids) for ids in client_indices]

    # ✅ 修复：使用 CLIENTS 常量，内部参数名改为 num_clients 避免歧义
    client_subsets = dirichlet_split(full_train_dataset, CLIENTS, alpha)

    client_train_test = []
    for subset in client_subsets:
        n = len(subset)
        train_size = int(0.75 * n)
        test_size = n - train_size
        client_train, client_local_test = torch.utils.data.random_split(
            subset, [train_size, test_size])
        client_train_test.append((client_train, client_local_test))

    return client_train_test, test_dataset
