# 训练状态

## 🚀 训练已开始！

训练正在后台运行中...

### 训练配置
- **批次大小**: 8
- **训练轮数**: 5 (测试运行)
- **最大序列长度**: 150
- **设备**: CPU (如果没有GPU)
- **数据量**: 
  - 训练集: 5,229条
  - 验证集: 1,120条

### 查看训练进度

```bash
# 查看训练日志（如果使用nohup）
tail -f nohup.out

# 或者查看检查点目录
ls -lh checkpoints/

# 查看训练历史（训练完成后）
cat checkpoints/training_history.json
```

### 训练完成后

1. **评估模型**:
```bash
source venv/bin/activate
python evaluate.py \
    --checkpoint ./checkpoints/best_model.pth \
    --test_file ./data/test.json \
    --image_dir /Users/wangzai/Downloads/NLMCXR_png \
    --save_results
```

2. **可视化结果**:
```bash
python visualize.py
```

### 注意事项

- 训练可能需要较长时间（每个epoch可能需要几分钟到十几分钟）
- 如果内存不足，可以减小batch_size
- 最佳模型会自动保存到 `checkpoints/best_model.pth`

### 完整训练（50 epochs）

如果测试运行成功，可以开始完整训练：

```bash
source venv/bin/activate
python train.py \
    --image_dir /Users/wangzai/Downloads/NLMCXR_png \
    --train_file ./data/train.json \
    --val_file ./data/val.json \
    --batch_size 16 \
    --epochs 50 \
    --save_dir ./checkpoints
```

