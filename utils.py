# utils.py
import torch
from torch.utils.data import DataLoader
from config import device


def make_loader(data, batch_size=64, shuffle=False, collate_fn=None):
    """
    统一将 Dataset 或 DataLoader 转为 DataLoader。
    避免调用方忘记包装导致维度错误。
    """
    if isinstance(data, DataLoader):
        return data
    kwargs = dict(batch_size=batch_size, shuffle=shuffle)
    if collate_fn is not None:
        kwargs['collate_fn'] = collate_fn
    return DataLoader(data, **kwargs)


def evaluate(model, data):
    """
    在给定 Dataset 或 DataLoader 上评估模型准确率。
    自动处理 Dataset → DataLoader 的转换。
    """
    loader = make_loader(data, batch_size=64, shuffle=False)
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in loader:
            if not isinstance(inputs, torch.Tensor):
                inputs = torch.stack(inputs) if isinstance(inputs, (list, tuple)) \
                         else torch.tensor(inputs)
            if not isinstance(labels, torch.Tensor):
                labels = torch.tensor(labels)
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total if total > 0 else 0.0


def extract_features(model, x):
    """仅使用卷积部分提取特征（不含全连接层）"""
    with torch.no_grad():
        out = model.conv1(x)
        out = model.conv2(out)
        out = torch.flatten(out, 1)
    return out


def compute_feature_variance(model, data):
    """
    提取所有样本的卷积特征，计算特征在样本间的方差均值。
    自动处理 Dataset → DataLoader 的转换。
    """
    loader = make_loader(data, batch_size=64, shuffle=False)
    model.eval()
    features_list = []
    with torch.no_grad():
        for inputs, _ in loader:
            if not isinstance(inputs, torch.Tensor):
                inputs = torch.stack(inputs) if isinstance(inputs, (list, tuple)) \
                         else torch.tensor(inputs)
            inputs = inputs.to(device)
            features = extract_features(model, inputs)
            features_list.append(features.cpu())
    features_all = torch.cat(features_list, dim=0)
    variance = torch.var(features_all, dim=0, unbiased=False).mean().item()
    return variance
