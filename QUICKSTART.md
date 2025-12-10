# 快速开始指南

本指南将帮助您快速开始使用医学图像到文本报告生成系统。

## 1. 环境设置

### 安装依赖

```bash
pip install -r requirements.txt
```

### 验证安装

```bash
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')"
python -c "import torchvision; print(f'Torchvision版本: {torchvision.__version__}')"
```

## 2. 数据准备

### 步骤1: 下载数据集

1. 访问 https://openi.nlm.nih.gov/faq
2. 下载IU X-Ray数据集
3. 解压到项目目录

### 步骤2: 组织数据

将数据组织成以下结构：

```
data/
├── images/              # X光图像文件
│   ├── image1.png
│   ├── image2.png
│   └── ...
├── train.json          # 训练集
├── val.json            # 验证集
└── test.json           # 测试集
```

### 步骤3: 准备JSON文件

每个JSON文件应包含以下格式：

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

**注意**: 如果您的数据集格式不同，请修改 `prepare_data.py` 脚本或手动转换数据格式。

## 3. 训练模型

### 基本训练（推荐用于小数据集）

```bash
python train.py \
    --image_dir ./data/images \
    --train_file ./data/train.json \
    --val_file ./data/val.json \
    --batch_size 8 \
    --epochs 30 \
    --lr 1e-4 \
    --save_dir ./checkpoints
```

### 完整训练（包含所有参数）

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
    --save_dir ./checkpoints
```

### 微调编码器（可选，需要更多计算资源）

```bash
python train.py \
    --image_dir ./data/images \
    --train_file ./data/train.json \
    --val_file ./data/val.json \
    --batch_size 8 \
    --epochs 50 \
    --encoder_trainable \
    --save_dir ./checkpoints
```

### 训练参数说明

- `--batch_size`: 根据GPU内存调整（8-32）
- `--epochs`: 训练轮数（建议30-50）
- `--lr`: 学习率（建议1e-4到5e-4）
- `--encoder_trainable`: 是否微调ResNet（会增加训练时间）

## 4. 监控训练

训练过程中会显示：
- 每个epoch的训练损失
- 验证损失
- BLEU分数
- ROUGE-L分数

最佳模型会自动保存到 `checkpoints/best_model.pth`

## 5. 评估模型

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

## 6. 可视化结果

### 绘制训练历史

```bash
python visualize.py \
    --history_file ./checkpoints/training_history.json \
    --plot_history \
    --output_dir ./plots
```

### 绘制评估结果

```bash
python visualize.py \
    --results_file ./results/evaluation_results.json \
    --plot_results \
    --output_dir ./plots
```

## 7. 常见问题

### Q: 内存不足怎么办？

A: 减小batch_size，例如：
```bash
--batch_size 4
```

### Q: 训练很慢怎么办？

A: 
1. 确保使用GPU（CUDA）
2. 减小模型大小（减少num_layers或embed_dim）
3. 不要使用 `--encoder_trainable` 选项

### Q: 模型性能不好怎么办？

A: 这是正常的，特别是对于小数据集。建议：
1. 增加训练轮数
2. 调整学习率
3. 使用更多数据增强
4. 在报告中讨论挑战和改进建议

### Q: 如何恢复训练？

A: 使用 `--resume` 参数：
```bash
python train.py \
    --resume ./checkpoints/checkpoint_epoch_20.pth \
    --image_dir ./data/images \
    --train_file ./data/train.json \
    --val_file ./data/val.json
```

## 8. 项目结构说明

```
.
├── models/              # 模型定义
│   ├── encoder.py      # CNN编码器
│   ├── decoder.py      # Transformer解码器
│   └── model.py        # 完整模型
├── utils/              # 工具函数
│   ├── data_loader.py  # 数据加载
│   └── metrics.py      # 评估指标
├── train.py            # 训练脚本
├── evaluate.py          # 评估脚本
├── visualize.py        # 可视化脚本
├── prepare_data.py     # 数据准备脚本
└── requirements.txt    # 依赖包
```

## 9. 下一步

1. 完成训练后，查看 `checkpoints/training_history.json` 了解训练过程
2. 运行评估脚本获取测试集结果
3. 使用可视化脚本生成图表
4. 准备演示幻灯片，包括：
   - 模型架构说明
   - 训练曲线
   - 评估指标（BLEU, ROUGE-L, Loss）
   - 示例预测结果
   - 挑战和改进建议

## 10. 获取帮助

如果遇到问题：
1. 检查数据格式是否正确
2. 确认所有依赖已安装
3. 查看错误信息并搜索解决方案
4. 参考README.md获取更多详细信息

祝您项目顺利！

