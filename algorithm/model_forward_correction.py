import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from .estimator_anchor import AnchorEstimator, LossBasedAnchorEstimator, ConfidenceBasedAnchorEstimator


class ForwardCorrection:
    """前向校正算法，用于处理噪声标签"""

    def __init__(self, model: nn.Module, estimator_type: str = 'loss_based',
                 correction_rate: float = 0.8, num_classes: int = 10):
        """
        Args:
            model: 神经网络模型
            estimator_type: 锚点估计器类型
            correction_rate: 标签校正率
            num_classes: 类别数量
        """
        self.model = model
        self.estimator_type = estimator_type
        self.correction_rate = correction_rate
        self.num_classes = num_classes

        # 初始化锚点估计器
        self.anchor_estimator = self._get_anchor_estimator()

        # 存储校正后的标签
        self.corrected_labels = {}
        self.correction_history = []

    def _get_anchor_estimator(self):
        """获取锚点估计器"""
        if self.estimator_type == 'loss_based':
            return LossBasedAnchorEstimator()
        elif self.estimator_type == 'confidence_based':
            return ConfidenceBasedAnchorEstimator()
        elif self.estimator_type == 'anchor':
            return AnchorEstimator(num_classes=self.num_classes)
        else:
            raise ValueError(f"Unknown estimator type: {self.estimator_type}")

    def fit(self, train_loader: torch.utils.data.DataLoader, device: torch.device,
            epochs: int = 5) -> Dict[str, List[int]]:
        """
        训练前向校正器

        Args:
            train_loader: 训练数据加载器
            device: 计算设备
            epochs: 训练轮数

        Returns:
            锚点估计结果
        """
        print("Training Forward Correction model...")

        # 先训练一次模型以获得初始预测
        self.model.to(device)
        self.model.train()

        for epoch in range(epochs):
            print(f"Epoch {epoch + 1}/{epochs}")

            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)

                self.model.zero_grad()
                outputs = self.model(inputs)
                loss = F.cross_entropy(outputs, labels)
                loss.backward()
                # 这里假设有优化器，后续会在main.py中设置

        # 使用训练后的模型进行锚点估计
        anchor_results = self.anchor_estimator.fit(self.model, train_loader, device)

        print(f"Found {len(anchor_results['clean_samples'])} clean samples")
        print(f"Found {len(anchor_results['noisy_samples'])} noisy samples")

        return anchor_results

    def correct_labels(self, data_loader: torch.utils.data.DataLoader,
                      device: torch.device) -> torch.Tensor:
        """
        校正标签

        Args:
            data_loader: 数据加载器
            device: 计算设备

        Returns:
            校正后的标签张量
        """
        self.model.eval()
        corrected_labels_list = []

        with torch.no_grad():
            for inputs, original_labels in data_loader:
                inputs = inputs.to(device)
                outputs = self.model(inputs)
                probabilities = F.softmax(outputs, dim=1)

                # 获取预测结果
                _, predicted = torch.max(probabilities, dim=1)

                # 使用置信度加权的标签校正
                confidence_weights = probabilities.max(dim=1)[0]

                # 对每个样本决定是否校正标签
                for i, (orig_label, pred_label, confidence) in enumerate(zip(original_labels, predicted, confidence_weights)):
                    if confidence > 0.7 and orig_label != pred_label:  # 高置信度且预测不同的样本
                        # 以correction_rate的概率校正标签
                        if torch.rand(1).item() < self.correction_rate:
                            corrected_labels_list.append(pred_label.item())
                            self.corrected_labels[i] = {
                                'original': orig_label.item(),
                                'corrected': pred_label.item(),
                                'confidence': confidence.item()
                            }
                        else:
                            corrected_labels_list.append(orig_label.item())
                    else:
                        corrected_labels_list.append(orig_label.item())

        return torch.tensor(corrected_labels_list)

    def get_correction_statistics(self) -> Dict[str, Any]:
        """获取标签校正统计信息"""
        if not self.corrected_labels:
            return {'corrections': 0, 'correction_rate': 0.0}

        corrections = len(self.corrected_labels)
        total_predictions = len(self.correction_history) if self.correction_history else 1

        return {
            'corrections': corrections,
            'correction_rate': corrections / total_predictions,
            'correction_details': self.corrected_labels
        }


class ProgressiveCorrection:
    """渐进式标签校正"""

    def __init__(self, model: nn.Module, correction_schedule: List[float] = None):
        """
        Args:
            model: 神经网络模型
            correction_schedule: 校正率调度列表，例如 [0.1, 0.3, 0.5, 0.7, 0.9]
        """
        self.model = model
        self.correction_schedule = correction_schedule or [0.1, 0.3, 0.5, 0.7, 0.9]
        self.current_stage = 0

    def update_correction_rate(self):
        """更新校正率"""
        if self.current_stage < len(self.correction_schedule):
            rate = self.correction_schedule[self.current_stage]
            self.current_stage += 1
            return rate
        else:
            return self.correction_schedule[-1]  # 使用最后一个校正率

    def should_correct(self, confidence: float, correction_rate: float) -> bool:
        """判断是否应该校正标签"""
        return confidence > (0.5 + correction_rate * 0.3)  # 动态置信度阈值


class SampleReweighting:
    """样本加权策略"""

    def __init__(self, reweighting_strategy: str = 'confidence'):
        """
        Args:
            reweighting_strategy: 加权策略 ('confidence', 'loss', 'uniform')
        """
        self.reweighting_strategy = reweighting_strategy
        self.sample_weights = {}

    def calculate_weights(self, model: nn.Module, data_loader: torch.utils.data.DataLoader,
                         device: torch.device) -> torch.Tensor:
        """
        计算样本权重

        Args:
            model: 神经网络模型
            data_loader: 数据加载器
            device: 计算设备

        Returns:
            样本权重张量
        """
        model.eval()
        weights = []

        with torch.no_grad():
            for inputs, labels in data_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)

                if self.reweighting_strategy == 'confidence':
                    probabilities = F.softmax(outputs, dim=1)
                    max_probs = probabilities.max(dim=1)[0]
                    # 高置信度样本获得更高权重
                    weight = max_probs ** 2

                elif self.reweighting_strategy == 'loss':
                    losses = F.cross_entropy(outputs, labels, reduction='none')
                    # 低损失样本获得更高权重
                    weight = 1 / (1 + losses)

                elif self.reweighting_strategy == 'uniform':
                    weight = torch.ones(len(labels), device=device)

                else:
                    raise ValueError(f"Unknown reweighting strategy: {self.reweighting_strategy}")

                weights.extend(weight.cpu().numpy())

        return torch.tensor(weights)

    def get_class_balanced_weights(self, labels: torch.Tensor, num_classes: int) -> torch.Tensor:
        """获取类别平衡权重"""
        class_counts = torch.bincount(labels, minlength=num_classes)
        total_samples = len(labels)

        # 计算每个类别的权重（逆频率）
        class_weights = total_samples / (class_counts.float() * num_classes)

        # 为每个样本分配对应类别的权重
        weights = class_weights[labels]

        return weights


def create_correction_model(model: nn.Module, correction_type: str = 'forward', **kwargs):
    """创建标签校正模型的工厂函数

    Args:
        model: 神经网络模型
        correction_type: 校正类型 ('forward', 'progressive')
        **kwargs: 传递给校正器的参数

    Returns:
        对应的标签校正器实例
    """
    if correction_type == 'forward':
        return ForwardCorrection(model, **kwargs)
    elif correction_type == 'progressive':
        return ProgressiveCorrection(model, **kwargs)
    else:
        raise ValueError(f"Unknown correction type: {correction_type}")


def create_reweighting_model(reweighting_strategy: str = 'confidence', **kwargs):
    """创建样本加权模型的工厂函数

    Args:
        reweighting_strategy: 加权策略
        **kwargs: 传递给加权器的参数

    Returns:
        对应的样本加权器实例
    """
    return SampleReweighting(reweighting_strategy, **kwargs)
