import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import json
import os
from datetime import datetime
from typing import Dict, Any

# 导入自定义模块
from utils import (
    NoisyDataset, set_seed, get_device, split_dataset, create_data_loaders,
    evaluate_model, save_checkpoint, load_checkpoint, save_results,
    print_progress, EarlyStopping, mixup_data, mixup_criterion
)
from algorithm.model_sce import get_loss_function
from algorithm.estimator_anchor import get_anchor_estimator
from algorithm.model_forward_correction import create_correction_model, create_reweighting_model


class SimpleCNN(nn.Module):
    """简单的卷积神经网络模型"""

    def __init__(self, num_classes=10, input_channels=3):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class NoisyLabelTrainer:
    """噪声标签训练器"""

    def __init__(self, config: Dict[str, Any]):
        """
        初始化训练器

        Args:
            config: 配置参数字典
        """
        self.config = config

        # 设置随机种子
        set_seed(config.get('seed', 42))

        # 获取设备
        self.device = get_device()
        print(f"Using device: {self.device}")

        # 初始化模型
        self.model = self._create_model()
        self.model.to(self.device)

        # 初始化损失函数
        self.criterion = get_loss_function(
            loss_type=config.get('loss_type', 'sce'),
            **config.get('loss_params', {})
        )

        # 初始化优化器
        self.optimizer = self._create_optimizer()

        # 初始化学习率调度器
        self.scheduler = self._create_scheduler()

        # 初始化早停机制
        self.early_stopping = EarlyStopping(
            patience=config.get('patience', 10),
            min_delta=config.get('min_delta', 0.001)
        )

        # 初始化标签校正器（如果启用）
        self.correction_model = None
        if config.get('use_label_correction', False):
            self.correction_model = create_correction_model(
                self.model,
                correction_type=config.get('correction_type', 'forward'),
                **config.get('correction_params', {})
            )

        # 初始化样本加权器（如果启用）
        self.reweighting_model = None
        if config.get('use_sample_reweighting', False):
            self.reweighting_model = create_reweighting_model(
                **config.get('reweighting_params', {})
            )

        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_accuracy': [],
            'val_precision': [],
            'val_recall': [],
            'val_f1_score': []
        }

    def _create_model(self) -> nn.Module:
        """创建模型"""
        model_type = self.config.get('model_type', 'cnn')
        num_classes = self.config.get('num_classes', 10)

        if model_type == 'cnn':
            input_channels = self.config.get('input_channels', 3)
            return SimpleCNN(num_classes=num_classes, input_channels=input_channels)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def _create_optimizer(self) -> optim.Optimizer:
        """创建优化器"""
        optimizer_type = self.config.get('optimizer', 'adam')
        lr = self.config.get('learning_rate', 0.001)
        weight_decay = self.config.get('weight_decay', 1e-4)

        if optimizer_type == 'adam':
            return optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_type == 'sgd':
            momentum = self.config.get('momentum', 0.9)
            return optim.SGD(self.model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unknown optimizer type: {optimizer_type}")

    def _create_scheduler(self) -> optim.lr_scheduler._LRScheduler:
        """创建学习率调度器"""
        scheduler_type = self.config.get('scheduler', 'step')

        if scheduler_type == 'step':
            step_size = self.config.get('step_size', 30)
            gamma = self.config.get('gamma', 0.1)
            return optim.lr_scheduler.StepLR(self.optimizer, step_size=step_size, gamma=gamma)
        elif scheduler_type == 'cosine':
            T_max = self.config.get('T_max', 100)
            return optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=T_max)
        elif scheduler_type == 'plateau':
            patience = self.config.get('scheduler_patience', 10)
            factor = self.config.get('factor', 0.5)
            return optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=patience, factor=factor)
        else:
            return None

    def train_epoch(self, train_loader: torch.utils.data.DataLoader) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()

            # 前向传播
            outputs = self.model(inputs)

            # 计算损失
            if self.config.get('use_mixup', False) and torch.rand(1).item() < 0.5:
                # 使用Mixup数据增强
                inputs, targets_a, targets_b, lam = mixup_data(inputs, labels)
                outputs = self.model(inputs)
                loss = mixup_criterion(self.criterion, outputs, targets_a, targets_b, lam)
            else:
                loss = self.criterion(outputs, labels)

            # 反向传播
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(train_loader)

    def train(self, train_loader: torch.utils.data.DataLoader,
              val_loader: torch.utils.data.DataLoader) -> Dict[str, Any]:
        """
        训练模型

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器

        Returns:
            训练历史和最终结果
        """
        print("Starting training...")
        start_time = datetime.now()

        for epoch in range(self.config.get('epochs', 100)):
            # 训练一个epoch
            train_loss = self.train_epoch(train_loader)

            # 验证
            val_metrics = evaluate_model(self.model, val_loader, self.criterion, self.device)

            # 更新学习率调度器
            if self.scheduler and self.config.get('scheduler') == 'plateau':
                self.scheduler.step(val_metrics['loss'])

            # 保存历史
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_accuracy'].append(val_metrics['accuracy'])
            self.history['val_precision'].append(val_metrics['precision'])
            self.history['val_recall'].append(val_metrics['recall'])
            self.history['val_f1_score'].append(val_metrics['f1_score'])

            # 打印进度
            print_progress(epoch, self.config.get('epochs', 100), train_loss, val_metrics)

            # 检查早停条件
            self.early_stopping(val_metrics['loss'])
            if self.early_stopping.early_stop:
                print(f"Early stopping at epoch {epoch + 1}")
                break

            # 学习率调度器步进（非plateau调度器）
            if self.scheduler and self.config.get('scheduler') != 'plateau':
                self.scheduler.step()

        end_time = datetime.now()
        training_time = (end_time - start_time).total_seconds()

        # 保存最佳模型
        self.save_model(os.path.join(self.config.get('output_dir', './'), 'best_model.pth'))

        results = {
            'history': self.history,
            'training_time': training_time,
            'best_val_accuracy': max(self.history['val_accuracy']),
            'final_val_accuracy': self.history['val_accuracy'][-1]
        }

        return results

    def test(self, test_loader: torch.utils.data.DataLoader) -> Dict[str, float]:
        """测试模型"""
        print("Testing model...")
        test_metrics = evaluate_model(self.model, test_loader, self.criterion, self.device)

        print("Test Results:")
        print(f"Test Loss: {test_metrics['loss']:.4f}")
        print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"Test Precision: {test_metrics['precision']:.4f}")
        print(f"Test Recall: {test_metrics['recall']:.4f}")
        print(f"Test F1-Score: {test_metrics['f1_score']:.4f}")

        return test_metrics

    def save_model(self, path: str):
        """保存模型"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        save_checkpoint(self.model, self.optimizer, len(self.history['train_loss']),
                       self.history['val_loss'][-1] if self.history['val_loss'] else 0, path)

    def load_model(self, path: str):
        """加载模型"""
        load_checkpoint(path, self.model, self.optimizer)

    def save_results(self, results: Dict[str, Any], path: str):
        """保存训练结果"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        save_results(results, path)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Noise Label Learning Training')
    parser.add_argument('--config', type=str, default='config.json', help='Configuration file path')
    parser.add_argument('--data_path', type=str, required=True, help='Path to dataset')
    parser.add_argument('--output_dir', type=str, default='./output', help='Output directory')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--loss_type', type=str, default='sce', help='Loss function type')
    parser.add_argument('--use_label_correction', action='store_true', help='Use label correction')
    parser.add_argument('--use_sample_reweighting', action='store_true', help='Use sample reweighting')

    args = parser.parse_args()

    # 加载配置
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = json.load(f)
    else:
        config = {}

    # 更新配置参数
    config.update({
        'data_path': args.data_path,
        'output_dir': args.output_dir,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'learning_rate': args.learning_rate,
        'loss_type': args.loss_type,
        'use_label_correction': args.use_label_correction,
        'use_sample_reweighting': args.use_sample_reweighting
    })

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 保存配置
    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    # 初始化训练器并开始训练
    trainer = NoisyLabelTrainer(config)

    # 这里需要加载数据 - 这是一个示例，实际使用时需要根据数据格式调整
    # train_dataset, val_dataset, test_dataset = load_your_data(args.data_path)
    # train_loader, val_loader, test_loader = create_data_loaders(
    #     train_dataset, val_dataset, test_dataset, batch_size=config['batch_size']
    # )

    print("Configuration:")
    print(json.dumps(config, indent=2))
    print("\nNote: Please implement data loading according to your dataset format")
    print("Example data loading code should be added in the main function")


if __name__ == "__main__":
    main()
