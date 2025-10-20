import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, List, Dict, Any
from scipy import stats
import math


class AnchorEstimator:
    """锚点估计器，用于识别干净样本和噪声样本"""

    def __init__(self, num_classes: int = 10, threshold: float = 0.5):
        """
        Args:
            num_classes: 类别数量
            threshold: 判断样本是否为锚点的阈值
        """
        self.num_classes = num_classes
        self.threshold = threshold
        self.clean_samples = []
        self.noisy_samples = []

    def fit(self, model: nn.Module, data_loader: torch.utils.data.DataLoader,
            device: torch.device) -> Dict[str, List[int]]:
        """
        训练锚点估计器

        Args:
            model: 训练好的模型
            data_loader: 数据加载器
            device: 计算设备

        Returns:
            包含干净样本和噪声样本索引的字典
        """
        model.eval()
        all_losses = []
        all_indices = []
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for batch_idx, (inputs, labels) in enumerate(data_loader):
                inputs, labels = inputs.to(device), labels.to(device)

                outputs = model(inputs)
                losses = F.cross_entropy(outputs, labels, reduction='none')

                # 获取预测结果
                _, predicted = torch.max(outputs, 1)

                all_losses.extend(losses.cpu().numpy())
                all_indices.extend(range(batch_idx * data_loader.batch_size,
                                       batch_idx * data_loader.batch_size + len(labels)))
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # 基于损失值识别锚点（干净样本）
        losses = np.array(all_losses)
        indices = np.array(all_indices)
        predictions = np.array(all_predictions)
        labels = np.array(all_labels)

        # 计算每个类别的损失阈值
        clean_indices = []
        noisy_indices = []

        for class_id in range(self.num_classes):
            # 获取属于当前类别的样本
            class_mask = labels == class_id
            class_losses = losses[class_mask]
            class_indices = indices[class_mask]

            if len(class_losses) == 0:
                continue

            # 使用高斯混合模型或简单的统计方法来区分干净样本和噪声样本
            # 这里使用简单的阈值方法：损失较小的样本认为是干净的
            mean_loss = np.mean(class_losses)
            std_loss = np.std(class_losses)

            # 认为损失在均值-1个标准差范围内的样本是干净的
            threshold = mean_loss + std_loss * 0.5

            clean_mask = class_losses < threshold
            clean_indices.extend(class_indices[clean_mask])
            noisy_indices.extend(class_indices[~clean_mask])

        # 进一步筛选：只有当预测正确的样本才是真正的锚点
        final_clean_indices = []
        for idx in clean_indices:
            if predictions[indices == idx][0] == labels[indices == idx][0]:
                final_clean_indices.append(idx)

        return {
            'clean_samples': final_clean_indices,
            'noisy_samples': noisy_indices
        }

    def estimate_noise_rate(self, clean_samples: List[int], noisy_samples: List[int],
                          total_samples: int) -> float:
        """
        基于锚点估计噪声率

        Args:
            clean_samples: 干净样本索引列表
            noisy_samples: 噪声样本索引列表
            total_samples: 总样本数量

        Returns:
            估计的噪声率
        """
        if len(clean_samples) + len(noisy_samples) == 0:
            return 0.0

        estimated_noise_rate = len(noisy_samples) / (len(clean_samples) + len(noisy_samples))
        return estimated_noise_rate


class LossBasedAnchorEstimator:
    """基于损失的锚点估计器"""

    def __init__(self, contamination_rate: float = 0.1):
        """
        Args:
            contamination_rate: 预估的噪声率
        """
        self.contamination_rate = contamination_rate

    def fit(self, model: nn.Module, data_loader: torch.utils.data.DataLoader,
            device: torch.device) -> Dict[str, List[int]]:
        """
        基于损失分布拟合锚点估计器

        Args:
            model: 训练好的模型
            data_loader: 数据加载器
            device: 计算设备

        Returns:
            包含干净样本和噪声样本索引的字典
        """
        model.eval()
        all_losses = []
        all_indices = []

        with torch.no_grad():
            for batch_idx, (inputs, labels) in enumerate(data_loader):
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                losses = F.cross_entropy(outputs, labels, reduction='none')

                all_losses.extend(losses.cpu().numpy())
                all_indices.extend(range(batch_idx * data_loader.batch_size,
                                       batch_idx * data_loader.batch_size + len(labels)))

        losses = np.array(all_losses)
        indices = np.array(all_indices)

        # 使用高斯混合模型拟合损失分布
        # 假设有两个高斯分布：干净样本（低损失）和噪声样本（高损失）
        try:
            # 简单的高斯混合模型实现
            # 计算损失的统计量
            mean_loss = np.mean(losses)
            std_loss = np.std(losses)

            # 假设干净样本的损失服从截断高斯分布
            # 使用3-sigma法则来识别异常值
            lower_bound = mean_loss - 2 * std_loss
            upper_bound = mean_loss + 2 * std_loss

            clean_mask = (losses >= lower_bound) & (losses <= upper_bound)
            clean_indices = indices[clean_mask].tolist()
            noisy_indices = indices[~clean_mask].tolist()

        except Exception as e:
            print(f"Warning: GMM fitting failed, using fallback method. Error: {e}")
            # 备用方法：使用分位数
            q75 = np.percentile(losses, 75)
            q25 = np.percentile(losses, 25)
            iqr = q75 - q25
            upper_bound = q75 + 1.5 * iqr

            clean_mask = losses <= upper_bound
            clean_indices = indices[clean_mask].tolist()
            noisy_indices = indices[~clean_mask].tolist()

        return {
            'clean_samples': clean_indices,
            'noisy_samples': noisy_indices
        }


class ConfidenceBasedAnchorEstimator:
    """基于置信度的锚点估计器"""

    def __init__(self, confidence_threshold: float = 0.8):
        """
        Args:
            confidence_threshold: 置信度阈值，高于此值认为是锚点
        """
        self.confidence_threshold = confidence_threshold

    def fit(self, model: nn.Module, data_loader: torch.utils.data.DataLoader,
            device: torch.device) -> Dict[str, List[int]]:
        """
        基于预测置信度识别锚点

        Args:
            model: 训练好的模型
            data_loader: 数据加载器
            device: 计算设备

        Returns:
            包含干净样本和噪声样本索引的字典
        """
        model.eval()
        clean_indices = []
        noisy_indices = []
        all_indices = []

        with torch.no_grad():
            for batch_idx, (inputs, labels) in enumerate(data_loader):
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)

                # 计算预测概率
                probabilities = F.softmax(outputs, dim=1)
                max_probs, predictions = torch.max(probabilities, dim=1)

                # 获取样本索引
                batch_indices = list(range(batch_idx * data_loader.batch_size,
                                         batch_idx * data_loader.batch_size + len(labels)))

                # 根据置信度和预测正确性判断
                for i, (prob, pred, label) in enumerate(zip(max_probs, predictions, labels)):
                    sample_idx = batch_indices[i]

                    if prob > self.confidence_threshold and pred == label:
                        clean_indices.append(sample_idx)
                    else:
                        noisy_indices.append(sample_idx)

        return {
            'clean_samples': clean_indices,
            'noisy_samples': noisy_indices
        }


def get_anchor_estimator(estimator_type: str = 'loss_based', **kwargs):
    """获取锚点估计器的工厂函数

    Args:
        estimator_type: 估计器类型 ('loss_based', 'confidence_based', 'anchor')
        **kwargs: 传递给估计器的参数

    Returns:
        对应的锚点估计器实例
    """
    estimators = {
        'loss_based': LossBasedAnchorEstimator,
        'confidence_based': ConfidenceBasedAnchorEstimator,
        'anchor': AnchorEstimator
    }

    if estimator_type not in estimators:
        raise ValueError(f"Unknown estimator type: {estimator_type}. Available types: {list(estimators.keys())}")

    return estimators[estimator_type](**kwargs)
