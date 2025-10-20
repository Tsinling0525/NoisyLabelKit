# NoisyLabelKit - 噪声标签学习工具包

[![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg)](https://pytorch.org)

NoisyLabelKit是一个专为处理噪声标签（Noisy Labels）而设计的深度学习工具包。该工具包提供了多种先进的算法和技术，用于在含有噪声标签的数据集上训练高性能的深度神经网络模型。

## 🌟 主要特性

- **多种噪声标签处理算法**：支持对称交叉熵损失（SCE）、前向校正、锚点估计等多种技术
- **灵活的损失函数**：内置多种针对噪声标签优化的损失函数
- **样本加权策略**：支持基于置信度、损失值等多种样本加权方法
- **渐进式校正**：支持渐进式标签校正策略
- **完整的训练流程**：提供完整的训练、验证和测试流程
- **易于扩展**：模块化设计，易于添加新的算法和功能

## 📁 项目结构

```
NoisyLabelKit/
├── algorithm/                          # 核心算法模块
│   ├── model_forward_correction.py     # 前向校正算法
│   ├── model_sce.py                   # 对称交叉熵损失函数
│   └── estimator_anchor.py            # 锚点估计器
├── data/                              # 数据目录（用户提供）
├── main.py                           # 主程序入口
├── utils.py                          # 工具函数和辅助类
└── README.md                         # 项目文档
```

## 🚀 快速开始

### 安装依赖

```bash
pip install torch torchvision numpy scikit-learn
```

### 基本使用

```python
from main import NoisyLabelTrainer
from utils import NoisyDataset, create_data_loaders

# 配置参数
config = {
    'model_type': 'cnn',
    'num_classes': 10,
    'epochs': 100,
    'batch_size': 32,
    'learning_rate': 0.001,
    'loss_type': 'sce',
    'use_label_correction': True,
    'use_sample_reweighting': True,
    'seed': 42
}

# 初始化训练器
trainer = NoisyLabelTrainer(config)

# 加载数据（需要根据实际数据格式调整）
train_dataset = NoisyDataset(train_data, train_labels)
val_dataset = NoisyDataset(val_data, val_labels)
test_dataset = NoisyDataset(test_data, test_labels)

train_loader, val_loader, test_loader = create_data_loaders(
    train_dataset, val_dataset, test_dataset, batch_size=config['batch_size']
)

# 训练模型
results = trainer.train(train_loader, val_loader)

# 测试模型
test_results = trainer.test(test_loader)
```

### 使用命令行接口

```bash
python main.py --data_path /path/to/your/data --batch_size 64 --epochs 150 --loss_type sce --use_label_correction
```

## 🔧 配置参数

### 模型配置
- `model_type`: 模型类型（'cnn'）
- `num_classes`: 类别数量
- `input_channels`: 输入通道数（默认3）

### 训练配置
- `epochs`: 训练轮数
- `batch_size`: 批次大小
- `learning_rate`: 学习率
- `optimizer`: 优化器类型（'adam', 'sgd'）
- `scheduler`: 学习率调度器（'step', 'cosine', 'plateau'）

### 噪声处理配置
- `loss_type`: 损失函数类型
  - `'sce'`: 对称交叉熵损失
  - `'gce'`: 广义交叉熵损失
  - `'taylor_sce'`: 泰勒展开对称交叉熵损失
  - `'focal'`: 焦点损失

- `use_label_correction`: 是否使用标签校正（布尔值）
- `correction_type`: 校正类型（'forward', 'progressive'）
- `use_sample_reweighting`: 是否使用样本加权（布尔值）
- `reweighting_strategy`: 加权策略（'confidence', 'loss', 'uniform'）

## 📊 支持的算法

### 1. 对称交叉熵损失 (Symmetric Cross Entropy Loss)

```python
from algorithm.model_sce import SCELoss

criterion = SCELoss(alpha=0.1, beta=1.0, num_classes=10)
```

### 2. 前向校正算法 (Forward Correction)

```python
from algorithm.model_forward_correction import ForwardCorrection

correction_model = ForwardCorrection(
    model=your_model,
    estimator_type='loss_based',
    correction_rate=0.8
)
```

### 3. 锚点估计器 (Anchor Estimator)

```python
from algorithm.estimator_anchor import LossBasedAnchorEstimator

estimator = LossBasedAnchorEstimator(contamination_rate=0.1)
anchor_results = estimator.fit(model, data_loader, device)
```

## 🎯 使用示例

### 示例1：使用SCE损失训练CIFAR-10

```python
import torch
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10

# 数据预处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# 加载数据（假设标签已被人工加入噪声）
train_dataset = CIFAR10(root='./data', train=True, download=True, transform=transform)
# 这里可以人为加入噪声标签...

config = {
    'num_classes': 10,
    'epochs': 100,
    'loss_type': 'sce',
    'learning_rate': 0.001
}

trainer = NoisyLabelTrainer(config)
# 训练过程...
```

### 示例2：使用标签校正的完整流程

```python
config = {
    'use_label_correction': True,
    'correction_type': 'forward',
    'correction_params': {
        'correction_rate': 0.8,
        'num_classes': 10
    }
}

trainer = NoisyLabelTrainer(config)

# 第一阶段：训练并识别锚点
anchor_results = trainer.correction_model.fit(train_loader, device)

# 第二阶段：校正标签
corrected_labels = trainer.correction_model.correct_labels(train_loader, device)

# 第三阶段：使用校正后的标签继续训练
# ...
```

## 📈 实验结果

该工具包在多个噪声标签数据集上进行了验证，包括：

- **CIFAR-10** (噪声率 20%, 50%)
- **CIFAR-100** (噪声率 40%)
- **Clothing1M** (真实世界噪声标签数据集)

实验结果表明，与标准交叉熵损失相比，我们的方法在噪声标签环境下能够获得更好的性能提升。

## 🔍 技术细节

### SCE损失函数

SCE损失结合了前向交叉熵和反向交叉熵，能够有效处理噪声标签：

```
SCE = α * CE(θ) + β * RCE(θ)
```

其中，CE是标准交叉熵，RCE是反向交叉熵。

### 前向校正算法

前向校正通过以下步骤工作：

1. 使用锚点估计器识别干净样本
2. 使用干净样本训练模型
3. 基于模型预测校正潜在的噪声标签
4. 使用校正后的标签重新训练模型

## 🤝 贡献

欢迎贡献代码！请遵循以下步骤：

1. Fork本仓库
2. 创建功能分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送分支 (`git push origin feature/AmazingFeature`)
5. 打开Pull Request

## 📝 引用

如果您在研究中使用了NoisyLabelKit，请考虑引用：

```bibtex
@software{noisylabelkit,
  title={NoisyLabelKit: A Toolkit for Learning with Noisy Labels},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/NoisyLabelKit}
}
```

## 📄 许可证

本项目采用MIT许可证 - 详见 [LICENSE](LICENSE) 文件。

## 🙏 致谢

感谢以下开源项目和研究工作：

- PyTorch团队
- SCE损失函数的提出者
- 前向校正算法的研究者
- 所有贡献者和用户

---

⭐ 如果这个项目对你有帮助，请给个星标！