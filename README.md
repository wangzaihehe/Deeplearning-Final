# 医学图像到文本报告生成

这是一个基于深度学习的医学图像到文本报告生成系统，使用CNN编码器和Transformer解码器架构，从胸部X光图像生成诊断报告。

## 快速开始（三步流程）

1. **准备数据** - 下载IU X-Ray数据集并转换为JSON格式
2. **训练模型** - 运行 `python train.py` 
3. **评估结果** - 运行 `python evaluate.py`

就是这么简单！详细说明见下方。

## 项目结构

```
.
├── models/              # 模型定义
│   ├── __init__.py
│   ├── encoder.py      # CNN图像编码器
│   ├── decoder.py      # Transformer文本解码器
│   └── model.py        # 完整模型
├── utils/              # 工具函数
│   ├── __init__.py
│   ├── data_loader.py  # 数据加载和预处理
│   └── metrics.py      # 评估指标（BLEU, ROUGE-L等）
├── train.py            # 训练脚本
├── evaluate.py         # 评估脚本
├── requirements.txt    # 依赖包
└── README.md          # 项目说明
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 数据集准备

本项目使用Indiana University Chest X-ray Collect (IU X-Ray)数据集。

### 数据集下载

根据IU X-Ray数据集页面（https://openi.nlm.nih.gov/faq），您需要下载以下内容：

**必需下载的文件：**

1. **PNG图像文件** - 点击"PNG images"链接下载
   - 包含所有胸部X光图像（PNG格式，推荐使用）
   - 或者下载DICOM格式图像（需要转换为PNG）

2. **报告文件** - 点击"Reports"链接下载
   - 包含与图像关联的文本报告
   - 通常为XML格式，包含诊断信息

**下载步骤：**

1. 访问 https://openi.nlm.nih.gov/faq
2. 找到"Chest X-ray images in Open-i (Indiana University Chest X-ray Collect)"部分
3. 下载以下内容：
   - **PNG images** - 图像文件（推荐）
   - **Reports** - 报告文件（必需）
4. 解压下载的文件
5. 将数据组织成以下结构：

```
data/
├── images/           # X光图像文件
│   ├── image1.png
│   ├── image2.png
│   └── ...
├── train.json       # 训练集（JSON格式）
├── val.json         # 验证集（JSON格式）
└── test.json        # 测试集（JSON格式）
```

### JSON文件格式

每个JSON文件应包含一个列表，每个元素是一个字典：

```json
[
  {
    "image_path": "images/image1.png",
    "report": "Frontal chest X-ray showing cardiomegaly with pulmonary edema."
  },
  {
    "image_path": "images/image2.png",
    "report": "Normal chest X-ray."
  }
]
```

如果数据集使用不同的字段名（如`findings`或`impression`），代码会自动适配。

## 训练模型

### 基本训练

```bash
python train.py \
    --image_dir ./data/images \
    --train_file ./data/train.json \
    --val_file ./data/val.json \
    --batch_size 16 \
    --epochs 50 \
    --lr 1e-4 \
    --save_dir ./checkpoints
```

### 高级选项

```bash
python train.py \
    --image_dir ./data/images \
    --train_file ./data/train.json \
    --val_file ./data/val.json \
    --test_file ./data/test.json \
    --batch_size 16 \
    --epochs 50 \
    --lr 1e-4 \
    --embed_dim 512 \
    --num_heads 8 \
    --num_layers 6 \
    --max_length 200 \
    --save_dir ./checkpoints \
    --encoder_trainable  # 微调编码器（可选）
```

### 参数说明

- `--image_dir`: 图像文件目录
- `--train_file`: 训练集JSON文件路径
- `--val_file`: 验证集JSON文件路径
- `--test_file`: 测试集JSON文件路径（可选）
- `--batch_size`: 批次大小（默认16）
- `--epochs`: 训练轮数（默认50）
- `--lr`: 学习率（默认1e-4）
- `--embed_dim`: 嵌入维度（默认512）
- `--num_heads`: Transformer注意力头数（默认8）
- `--num_layers`: Transformer层数（默认6）
- `--max_length`: 最大序列长度（默认200）
- `--save_dir`: 模型保存目录（默认./checkpoints）
- `--encoder_trainable`: 是否微调CNN编码器（默认False）
- `--resume`: 恢复训练的检查点路径（可选）

## 评估模型

### 评估测试集

```bash
python evaluate.py \
    --checkpoint ./checkpoints/best_model.pth \
    --test_file ./data/test.json \
    --image_dir ./data/images \
    --save_results \
    --output_dir ./results
```

### 单张图像预测

```bash
python evaluate.py \
    --checkpoint ./checkpoints/best_model.pth \
    --single_image ./data/images/example.png
```

## 评估指标

模型会计算以下指标：

1. **BLEU分数**: 评估生成文本与参考文本的n-gram重叠度
2. **ROUGE-L分数**: 基于最长公共子序列的评估指标
3. **损失值**: 交叉熵损失

这些指标会在训练和评估过程中自动计算并报告。

## 模型架构

### 编码器（Encoder）
- 使用预训练的ResNet50作为backbone
- 提取图像特征并映射到固定维度（默认512维）
- 支持冻结或微调ResNet参数

### 解码器（Decoder）
- 基于Transformer架构
- 使用位置编码和多头自注意力机制
- 自回归生成文本序列

### 训练策略
- 使用Teacher Forcing进行训练
- 梯度裁剪防止梯度爆炸
- 学习率衰减策略
- 支持检查点保存和恢复

## 结果分析

训练完成后，会在`save_dir`目录下生成：

- `best_model.pth`: 最佳模型（基于验证集BLEU分数）
- `checkpoint_epoch_*.pth`: 定期保存的检查点
- `vocab.json`: 词汇表
- `training_history.json`: 训练历史（损失和指标）

评估结果会保存在`results/evaluation_results.json`中，包含：
- 整体指标（平均BLEU、ROUGE-L）
- 每个样本的预测结果和分数

## 注意事项

1. **数据集较小**: 由于数据集规模限制，模型可能不会达到完美性能。这是正常的，重点在于展示方法和分析结果。

2. **计算资源**: 训练需要GPU支持。如果没有GPU，可以：
   - 减小batch_size
   - 减少模型参数（embed_dim, num_layers等）
   - 使用较小的图像尺寸

3. **数据预处理**: 确保图像文件路径正确，JSON格式符合要求。

4. **内存管理**: 如果遇到内存不足，可以：
   - 减小batch_size
   - 减少num_workers
   - 使用梯度累积

## 改进建议

如果模型性能不佳，可以考虑：

1. **数据增强**: 增加更多的图像变换
2. **预训练**: 使用医学图像预训练的模型
3. **架构改进**: 
   - 使用更强大的编码器（如EfficientNet）
   - 增加注意力机制
   - 使用Beam Search解码
4. **训练策略**:
   - 调整学习率
   - 使用不同的优化器
   - 增加训练数据
5. **后处理**: 使用语言模型进行文本后处理

## 许可证

本项目仅用于学术研究目的。

## 参考文献

- Indiana University Chest X-ray Collect: https://openi.nlm.nih.gov/
- Transformer: "Attention Is All You Need" (Vaswani et al., 2017)
- ResNet: "Deep Residual Learning for Image Recognition" (He et al., 2016)

