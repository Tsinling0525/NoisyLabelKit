import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
from typing import Tuple, List, Dict, Any
import json
import os
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


class NoisyDataset(Dataset):
    """处理噪声标签的数据集类"""

    def __init__(self, data: torch.Tensor, labels: torch.Tensor, transform=None):
        """
        Args:
            data: 图像数据或特征数据
            labels: 对应的标签（可能包含噪声）
            transform: 数据预处理变换
        """
        self.data = data
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        label = self.labels[idx]

        if self.transform:
            sample = self.transform(sample)

        return sample, label


def set_seed(seed: int = 42):
    """设置随机种子以保证实验可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """获取可用的设备（GPU或CPU）"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def calculate_noise_rate(labels: torch.Tensor, true_labels: torch.Tensor = None) -> float:
    """计算噪声率"""
    if true_labels is None:
        # 如果没有真实标签，返回0（假设都是干净的）
        return 0.0

    total_samples = len(labels)
    noisy_samples = (labels != true_labels).sum().item()
    return noisy_samples / total_samples


def split_dataset(dataset: Dataset, train_ratio: float = 0.8, val_ratio: float = 0.1) -> Tuple[Dataset, Dataset, Dataset]:
    """划分数据集为训练集、验证集和测试集"""
    total_size = len(dataset)
    train_size = int(total_size * train_ratio)
    val_size = int(total_size * val_ratio)
    test_size = total_size - train_size - val_size

    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_dataset, test_size]
    )

    return train_dataset, val_dataset, test_dataset


def create_data_loaders(train_dataset: Dataset, val_dataset: Dataset, test_dataset: Dataset,
                       batch_size: int = 32, num_workers: int = 2) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """创建数据加载器"""
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader


def evaluate_model(model: nn.Module, data_loader: DataLoader, criterion, device) -> Dict[str, float]:
    """评估模型性能"""
    model.eval()
    total_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(data_loader)

    # 计算准确率、精确率、召回率和F1分数
    accuracy = accuracy_score(all_labels, all_predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_predictions, average='weighted')

    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }


def save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, epoch: int, loss: float, path: str):
    """保存模型检查点"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }
    torch.save(checkpoint, path)


def load_checkpoint(path: str, model: nn.Module, optimizer: torch.optim.Optimizer = None):
    """加载模型检查点"""
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    return checkpoint.get('epoch', 0), checkpoint.get('loss', 0)


def save_results(results: Dict[str, Any], path: str):
    """保存实验结果"""
    with open(path, 'w') as f:
        json.dump(results, f, indent=2)


def load_config(config_path: str) -> Dict[str, Any]:
    """加载配置文件"""
    with open(config_path, 'r') as f:
        return json.load(f)


def print_progress(epoch: int, total_epochs: int, train_loss: float, val_metrics: Dict[str, float]):
    """打印训练进度"""
    print(f"Epoch {epoch+1}/{total_epochs}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Val Loss: {val_metrics['loss']:.4f}")
    print(f"Val Accuracy: {val_metrics['accuracy']:.4f}")
    print(f"Val Precision: {val_metrics['precision']:.4f}")
    print(f"Val Recall: {val_metrics['recall']:.4f}")
    print(f"Val F1-Score: {val_metrics['f1_score']:.4f}")
    print("-" * 50)


class EarlyStopping:
    """早停机制"""

    def __init__(self, patience: int = 7, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss: float):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0):
    """Mixup数据增强"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]

    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Mixup损失函数"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)
