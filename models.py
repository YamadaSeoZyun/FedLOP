# models.py
import torch
import torch.nn as nn
from config import device


class CNN_CIFAR10_New(nn.Module):
    def __init__(self, in_features=3, num_classes=10, dim=1600, dim1=512):
        """
        Parameter description:
          in_features : 输入通道数（CIFAR-10 为 3）
          dim         : 卷积池化后展平维度（64 * 5 * 5 = 1600）
          dim1        : fc1 输出维度
        """
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_features, 32, kernel_size=5,
                      padding=0, stride=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2))
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=5,
                      padding=0, stride=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2))
        )

        self.fc1 = nn.Sequential(
            nn.Linear(dim, dim1),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3)
        )

        self.fc = nn.Linear(dim1, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.fc(x)
        return x


def cnn_cifar10():
    return CNN_CIFAR10_New().to(device)
