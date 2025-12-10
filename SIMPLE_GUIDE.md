# 简化流程指南

## 三步完成项目

### 步骤1: 准备数据 📥

1. 从 https://openi.nlm.nih.gov/faq 下载：
   - PNG图像文件
   - 报告文件（XML格式）

2. 将数据转换为JSON格式（参考 `DATA_PREPARATION.md`）

3. 组织成以下结构：
```
data/
├── images/          # 所有PNG图像
├── train.json       # 训练集
├── val.json         # 验证集
└── test.json        # 测试集
```

### 步骤2: 训练模型 🚀

```bash
python train.py \
    --image_dir ./data/images \
    --train_file ./data/train.json \
    --val_file ./data/val.json \
    --batch_size 16 \
    --epochs 50 \
    --save_dir ./checkpoints
```

训练完成后，最佳模型会保存在 `./checkpoints/best_model.pth`

### 步骤3: 评估模型 📊

```bash
python evaluate.py \
    --checkpoint ./checkpoints/best_model.pth \
    --test_file ./data/test.json \
    --image_dir ./data/images \
    --save_results
```

评估结果会保存在 `./results/evaluation_results.json`

## 就是这么简单！

**训练** → **评估** → **完成**

所有指标（BLEU、ROUGE-L、Loss）会自动计算和保存。

## 额外功能（可选）

- 可视化结果：`python visualize.py`
- 单张图像预测：`python evaluate.py --checkpoint ... --single_image ...`

