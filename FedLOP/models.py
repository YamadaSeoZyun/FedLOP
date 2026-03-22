# models.py
import torch.nn as nn
from config import device


class CNN_CIFAR10_New(nn.Module):
    def __init__(self, in_features=3, num_classes=10, dim=1600, dim1=512):
        """
         Parameter description:
         in_features: Number of input channels (3 for CIFAR-10)
         dim: Flattened dimension after convolution and pooling (64 * 5 * 5 = 1600)
         dim1: Output dimension of fc1
        """
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_features, 32, kernel_size=5, padding=0, stride=1, bias=True),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2))
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=5, padding=0, stride=1, bias=True),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2))
        )
        self.fc1 = nn.Sequential(
            nn.Linear(dim, dim1),
            nn.ReLU(inplace=True)
        )
        self.fc = nn.Linear(dim1, num_classes)

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = out.flatten(1)
        out = self.fc1(out)
        out = self.fc(out)
        return out


def cnn_cifar10():
    return CNN_CIFAR10_New().to(device)
