"""
NoisyLabelKit 使用示例

这个脚本展示了如何使用 NoisyLabelKit 进行噪声标签学习训练。
请根据你的实际数据格式修改数据加载部分。
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import json
import numpy as np
from torch.utils.data import TensorDataset

# 导入 NoisyLabelKit 模块
from main import NoisyLabelTrainer
from utils import NoisyDataset, create_data_loaders, set_seed


def generate_synthetic_noisy_data(num_samples=5000, num_classes=10, noise_rate=0.3):
    """
    生成合成噪声数据用于演示

    Args:
        num_samples: 样本数量
        num_classes: 类别数量
        noise_rate: 噪声率

    Returns:
        生成的数据和标签
    """
    print(f"Generating synthetic data with {noise_rate*100}% noise rate...")

    # 生成随机特征数据（模拟图像特征）
    features = torch.randn(num_samples, 3, 32, 32)

    # 生成真实标签
    true_labels = torch.randint(0, num_classes, (num_samples,))

    # 加入噪声标签
    noisy_labels = true_labels.clone()
    num_noisy = int(num_samples * noise_rate)

    # 随机选择样本并翻转其标签
    noisy_indices = torch.randperm(num_samples)[:num_noisy]
    for idx in noisy_indices:
        current_label = true_labels[idx].item()
        # 随机选择一个不同的标签作为噪声标签
        possible_labels = [i for i in range(num_classes) if i != current_label]
        noisy_label = np.random.choice(possible_labels)
        noisy_labels[idx] = noisy_label

    print(f"Generated {num_samples} samples with {num_noisy} noisy labels")
    print(f"Actual noise rate: {num_noisy/num_samples*100:.1f}%")

    return features, true_labels, noisy_labels


def load_cifar10_with_noise(noise_rate=0.3):
    """
    加载CIFAR-10数据集并加入噪声标签

    注意：这是一个示例，实际使用时需要安装torchvision
    """
    try:
        import torchvision
        from torchvision.datasets import CIFAR10

        print("Loading CIFAR-10 dataset...")

        # 数据变换
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

        # 加载训练集
        train_dataset = CIFAR10(root='./data', train=True, download=True, transform=transform)

        # 获取原始标签
        original_labels = torch.tensor(train_dataset.targets)

        # 加入噪声
        noisy_labels = original_labels.clone()
        num_samples = len(original_labels)
        num_noisy = int(num_samples * noise_rate)

        print(f"Adding {noise_rate*100}% noise to CIFAR-10 training set...")

        # 随机选择样本并翻转标签
        noisy_indices = torch.randperm(num_samples)[:num_noisy]
        for idx in noisy_indices:
            current_label = original_labels[idx].item()
            # 随机选择不同的错误标签
            possible_labels = [i for i in range(10) if i != current_label]
            noisy_label = np.random.choice(possible_labels)
            noisy_labels[idx] = noisy_label

        # 创建新的数据集，使用噪声标签
        noisy_dataset = TensorDataset(train_dataset.data, noisy_labels)

        return noisy_dataset, original_labels, noisy_labels

    except ImportError:
        print("torchvision not available, using synthetic data instead")
        return None, None, None


def main():
    """主函数"""
    print("NoisyLabelKit Example")
    print("=" * 50)

    # 设置随机种子
    set_seed(42)

    # 配置参数
    config = {
        'model_type': 'cnn',
        'num_classes': 10,
        'input_channels': 3,
        'epochs': 50,  # 为了演示，减少训练轮数
        'batch_size': 64,
        'learning_rate': 0.001,
        'optimizer': 'adam',
        'loss_type': 'sce',
        'loss_params': {
            'alpha': 0.1,
            'beta': 1.0,
            'num_classes': 10
        },
        'use_label_correction': True,
        'correction_type': 'forward',
        'correction_params': {
            'estimator_type': 'loss_based',
            'correction_rate': 0.8,
            'num_classes': 10
        },
        'use_sample_reweighting': True,
        'reweighting_params': {
            'reweighting_strategy': 'confidence'
        },
        'patience': 5,
        'seed': 42,
        'output_dir': './example_output'
    }

    # 保存配置
    import os
    os.makedirs(config['output_dir'], exist_ok=True)
    with open(os.path.join(config['output_dir'], 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    print("Configuration:")
    print(json.dumps(config, indent=2))

    # 生成或加载数据
    print("\nPreparing data...")

    # 尝试加载真实数据集，否则使用合成数据
    train_dataset, true_labels, noisy_labels = load_cifar10_with_noise(noise_rate=0.3)

    if train_dataset is None:
        print("Using synthetic data for demonstration")
        features, true_labels, noisy_labels = generate_synthetic_noisy_data(
            num_samples=5000, num_classes=10, noise_rate=0.3
        )
        # 创建数据集
        train_dataset = NoisyDataset(features, noisy_labels)

    # 分割数据集
    from utils import split_dataset
    train_dataset, val_dataset, test_dataset = split_dataset(
        train_dataset, train_ratio=0.7, val_ratio=0.15
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    # 创建数据加载器
    train_loader, val_loader, test_loader = create_data_loaders(
        train_dataset, val_dataset, test_dataset,
        batch_size=config['batch_size']
    )

    # 初始化训练器
    print("\nInitializing trainer...")
    trainer = NoisyLabelTrainer(config)

    # 训练模型
    print("\nStarting training...")
    results = trainer.train(train_loader, val_loader)

    # 测试模型
    print("\nTesting model...")
    test_results = trainer.test(test_loader)

    # 显示结果
    print("\n" + "=" * 50)
    print("TRAINING RESULTS")
    print("=" * 50)
    print(f"Best validation accuracy: {results['best_val_accuracy']:.4f}")
    print(f"Final validation accuracy: {results['final_val_accuracy']:.4f}")
    print(f"Training time: {results['training_time']:.2f} seconds")
    print(f"Test accuracy: {test_results['accuracy']:.4f}")
    print(f"Test F1-score: {test_results['f1_score']:.4f}")

    # 保存结果
    results_path = os.path.join(config['output_dir'], 'results.json')
    all_results = {
        'config': config,
        'training_results': results,
        'test_results': test_results,
        'actual_noise_rate': (noisy_labels != true_labels).float().mean().item() if 'noisy_labels' in locals() else None
    }

    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\nResults saved to: {results_path}")
    print(f"Model saved to: {os.path.join(config['output_dir'], 'best_model.pth')}")
    print("\nExample completed successfully!")


if __name__ == "__main__":
    main()
