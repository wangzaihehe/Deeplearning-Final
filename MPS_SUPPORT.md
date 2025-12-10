# MPS (Metal Performance Shaders) 支持

## ✅ 已启用MPS加速

代码已更新以支持Apple Silicon Mac的MPS GPU加速，训练速度将显著提升！

### 设备优先级
1. **MPS** (Apple Silicon GPU) - 优先使用
2. **CUDA** (NVIDIA GPU) - 如果可用
3. **CPU** - 备用

### 已修复的问题
- ✅ 自动检测并使用MPS设备
- ✅ 修复了`pin_memory`警告（MPS不支持pin_memory）
- ✅ 所有脚本都已更新（train.py, evaluate.py, test_model.py）

### 验证MPS支持

```bash
source venv/bin/activate
python3 -c "import torch; print(f'MPS可用: {torch.backends.mps.is_available()}')"
```

### 开始训练（使用MPS加速）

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

训练时会自动显示：`使用设备: mps`

### 性能提升

使用MPS后，训练速度通常比CPU快 **3-10倍**，具体取决于：
- Mac型号（M1/M2/M3等）
- 批次大小
- 模型复杂度

### 注意事项

1. **批次大小**: MPS可以支持更大的batch_size，可以尝试增加到16或32
2. **内存**: MPS使用统一内存，通常比CPU训练更高效
3. **兼容性**: 所有PyTorch操作都支持MPS

### 如果遇到问题

如果MPS不可用或出现问题，代码会自动回退到CPU模式。

