import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class SCELoss(nn.Module):
    """对称交叉熵损失函数（Symmetric Cross Entropy Loss）

    SCE损失结合了交叉熵损失和反向交叉熵损失，能够有效处理噪声标签。
    公式：SCE = CE + RCE，其中RCE是反向交叉熵损失。
    """

    def __init__(self, alpha: float = 0.1, beta: float = 1.0, num_classes: int = 10):
        """
        Args:
            alpha: 前向交叉熵损失的权重
            beta: 反向交叉熵损失的权重
            num_classes: 类别数量
        """
        super(SCELoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.num_classes = num_classes
        self.cross_entropy = nn.CrossEntropyLoss()

    def forward(self, pred: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        计算SCE损失

        Args:
            pred: 模型预测结果，形状为 (batch_size, num_classes)
            labels: 标签，形状为 (batch_size,)

        Returns:
            SCE损失值
        """
        ce = self.cross_entropy(pred, labels)

        # 计算反向交叉熵损失（Reverse Cross Entropy）
        pred = F.softmax(pred, dim=1)
        pred = torch.clamp(pred, min=1e-7, max=1.0)  # 避免log(0)

        # 创建one-hot编码的反向标签
        labels_one_hot = F.one_hot(labels, num_classes=self.num_classes).float()
        labels_one_hot = torch.clamp(labels_one_hot, min=1e-4, max=1.0)

        rce = (-1 * torch.sum(pred * torch.log(labels_one_hot), dim=1))

        # 计算最终的SCE损失
        loss = self.alpha * ce + self.beta * rce.mean()

        return loss


class GCELoss(nn.Module):
    """广义交叉熵损失（Generalized Cross Entropy Loss）

    GCE损失是另一种用于处理噪声标签的损失函数，通过q范数来调节损失。
    """

    def __init__(self, q: float = 0.7):
        """
        Args:
            q: GCE损失的参数，控制损失的鲁棒性
        """
        super(GCELoss, self).__init__()
        self.q = q

    def forward(self, pred: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        计算GCE损失

        Args:
            pred: 模型预测结果，形状为 (batch_size, num_classes)
            labels: 标签，形状为 (batch_size,)

        Returns:
            GCE损失值
        """
        pred = F.softmax(pred, dim=1)
        pred = torch.clamp(pred, min=1e-7, max=1.0)

        # 获取正确类别的预测概率
        y_pred = pred[range(pred.shape[0]), labels]

        loss = (1 - y_pred ** self.q) / self.q

        return loss.mean()


class TaylorSCELoss(nn.Module):
    """泰勒展开的对称交叉熵损失（Taylor Symmetric Cross Entropy Loss）

    这是SCE损失的一个变体，使用泰勒展开来近似计算。
    """

    def __init__(self, alpha: float = 0.1, beta: float = 1.0, num_classes: int = 10):
        """
        Args:
            alpha: 前向交叉熵损失的权重
            beta: 反向交叉熵损失的权重
            num_classes: 类别数量
        """
        super(TaylorSCELoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.num_classes = num_classes

    def forward(self, pred: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        计算泰勒展开的SCE损失

        Args:
            pred: 模型预测结果，形状为 (batch_size, num_classes)
            labels: 标签，形状为 (batch_size,)

        Returns:
            泰勒SCE损失值
        """
        ce = F.cross_entropy(pred, labels, reduction='none')

        # 计算softmax概率
        pred_softmax = F.softmax(pred, dim=1)

        # 创建目标概率分布（用于反向KL散度）
        target_prob = torch.zeros_like(pred_softmax).scatter_(1, labels.unsqueeze(1), 1)

        # 使用泰勒展开近似反向交叉熵
        log_pred = torch.log(pred_softmax + 1e-8)
        rce = -torch.sum(target_prob * log_pred, dim=1)

        loss = self.alpha * ce + self.beta * rce

        return loss.mean()


class FocalLoss(nn.Module):
    """焦点损失（Focal Loss）

    焦点损失可以帮助模型关注难分类的样本，减少简单样本的损失贡献。
    """

    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, num_classes: int = 10):
        """
        Args:
            alpha: 平衡参数
            gamma: 聚焦参数
            num_classes: 类别数量
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.num_classes = num_classes

    def forward(self, pred: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        计算焦点损失

        Args:
            pred: 模型预测结果，形状为 (batch_size, num_classes)
            labels: 标签，形状为 (batch_size,)

        Returns:
            焦点损失值
        """
        ce_loss = F.cross_entropy(pred, labels, reduction='none')
        pt = torch.exp(-ce_loss)

        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        return focal_loss.mean()


def get_loss_function(loss_type: str = 'sce', **kwargs):
    """获取损失函数的工厂函数

    Args:
        loss_type: 损失函数类型 ('sce', 'gce', 'taylor_sce', 'focal')
        **kwargs: 传递给损失函数的参数

    Returns:
        对应的损失函数实例
    """
    loss_functions = {
        'sce': SCELoss,
        'gce': GCELoss,
        'taylor_sce': TaylorSCELoss,
        'focal': FocalLoss
    }

    if loss_type not in loss_functions:
        raise ValueError(f"Unknown loss type: {loss_type}. Available types: {list(loss_functions.keys())}")

    return loss_functions[loss_type](**kwargs)
