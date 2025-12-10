"""
测试脚本 - 验证模型是否可以正常创建和运行
"""
import torch
import torch.nn as nn
from models.model import ImageToTextModel


def test_model_creation():
    """测试模型创建"""
    print("=" * 50)
    print("测试模型创建和基本功能")
    print("=" * 50)
    
    # 参数
    vocab_size = 1000
    batch_size = 2
    embed_dim = 512
    
    print(f"\n1. 创建模型...")
    print(f"   词汇表大小: {vocab_size}")
    print(f"   嵌入维度: {embed_dim}")
    
    model = ImageToTextModel(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        num_heads=8,
        num_layers=3,  # 使用较少的层数用于测试
        max_seq_length=50
    )
    
    # 计算参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"   总参数数量: {total_params:,}")
    print(f"   可训练参数: {trainable_params:,}")
    print("   ✓ 模型创建成功")
    
    # 测试前向传播
    print(f"\n2. 测试前向传播...")
    # 设备（优先使用MPS，然后是CUDA，最后是CPU）
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    model = model.to(device)
    model.eval()
    
    # 创建虚拟输入
    images = torch.randn(batch_size, 3, 224, 224).to(device)
    captions = torch.randint(0, vocab_size, (batch_size, 20)).to(device)
    
    print(f"   输入图像形状: {images.shape}")
    print(f"   输入文本形状: {captions.shape}")
    
    # 训练模式前向传播
    with torch.no_grad():
        output = model(images, captions)
        print(f"   输出形状: {output.shape}")
        print("   ✓ 训练模式前向传播成功")
    
    # 推理模式（生成）
    print(f"\n3. 测试文本生成...")
    with torch.no_grad():
        generated = model.generate(images, max_length=30)
        print(f"   生成序列形状: {generated.shape}")
        print(f"   生成序列示例: {generated[0][:10].cpu().numpy()}")
        print("   ✓ 文本生成成功")
    
    # 测试损失计算
    print(f"\n4. 测试损失计算...")
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    loss = criterion(output.reshape(-1, vocab_size), captions[:, 1:].transpose(0, 1).reshape(-1))
    print(f"   损失值: {loss.item():.4f}")
    print("   ✓ 损失计算成功")
    
    print("\n" + "=" * 50)
    print("所有测试通过！模型可以正常使用。")
    print("=" * 50)


def test_data_loader():
    """测试数据加载器"""
    print("\n" + "=" * 50)
    print("测试数据加载器")
    print("=" * 50)
    
    try:
        from utils.data_loader import MedicalImageDataset
        import json
        import os
        
        # 创建示例数据
        test_data = [
            {
                "image_path": "test1.png",
                "report": "Frontal chest X-ray showing cardiomegaly."
            },
            {
                "image_path": "test2.png",
                "report": "Normal chest X-ray."
            }
        ]
        
        # 保存临时JSON文件
        test_json = "test_data.json"
        with open(test_json, 'w', encoding='utf-8') as f:
            json.dump(test_data, f, ensure_ascii=False, indent=2)
        
        # 创建数据集（即使图像不存在）
        dataset = MedicalImageDataset(
            image_dir="./data/images",
            report_file=test_json,
            vocab=None,
            max_length=50,
            transform=None,
            split='test'
        )
        
        print(f"   数据集大小: {len(dataset)}")
        print(f"   词汇表大小: {dataset.vocab_size}")
        print("   ✓ 数据加载器创建成功")
        
        # 清理
        if os.path.exists(test_json):
            os.remove(test_json)
        
    except Exception as e:
        print(f"   ⚠ 数据加载器测试失败: {e}")
        print("   注意: 这可能是正常的，因为需要实际数据文件")


def test_metrics():
    """测试评估指标"""
    print("\n" + "=" * 50)
    print("测试评估指标")
    print("=" * 50)
    
    try:
        from utils.metrics import calculate_bleu, calculate_rouge_l
        
        reference = "Frontal chest X-ray showing cardiomegaly with pulmonary edema."
        candidate = "Chest X-ray shows cardiomegaly and pulmonary edema."
        
        bleu = calculate_bleu(reference, candidate)
        rouge = calculate_rouge_l(reference, candidate)
        
        print(f"   参考文本: {reference}")
        print(f"   候选文本: {candidate}")
        print(f"   BLEU分数: {bleu:.4f}")
        print(f"   ROUGE-L分数: {rouge:.4f}")
        print("   ✓ 评估指标计算成功")
        
    except Exception as e:
        print(f"   ⚠ 评估指标测试失败: {e}")


def main():
    """运行所有测试"""
    print("\n开始测试...\n")
    
    # 测试模型
    test_model_creation()
    
    # 测试数据加载器
    test_data_loader()
    
    # 测试评估指标
    test_metrics()
    
    print("\n" + "=" * 50)
    print("测试完成！")
    print("=" * 50)
    print("\n如果所有测试都通过，您可以开始准备数据并训练模型了。")
    print("请参考 QUICKSTART.md 获取详细的使用说明。\n")


if __name__ == '__main__':
    main()

