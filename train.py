"""
训练脚本
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import argparse
from tqdm import tqdm
import json

from models.model import ImageToTextModel
from utils.data_loader import get_data_loaders
from utils.metrics import calculate_metrics_batch, indices_to_text


def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')
    for images, captions, texts in pbar:
        images = images.to(device)
        captions = captions.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        output = model(images, captions)  # (seq_len, batch_size, vocab_size)
        
        # 计算损失（忽略开始标记）
        output = output[1:].reshape(-1, output.size(-1))  # ((seq_len-1)*batch_size, vocab_size)
        targets = captions[:, 1:].transpose(0, 1).reshape(-1)  # ((seq_len-1)*batch_size)
        
        loss = criterion(output, targets)
        
        # 反向传播
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    return avg_loss


def validate(model, val_loader, criterion, device, vocab, epoch):
    """验证"""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    all_predictions = []
    all_references = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f'Epoch {epoch} [Val]')
        for images, captions, texts in pbar:
            images = images.to(device)
            captions = captions.to(device)
            
            # 计算损失
            output = model(images, captions)
            output = output[1:].reshape(-1, output.size(-1))
            targets = captions[:, 1:].transpose(0, 1).reshape(-1)
            loss = criterion(output, targets)
            
            total_loss += loss.item()
            num_batches += 1
            
            # 生成预测（先编码图像）
            with torch.no_grad():
                image_features = model.encoder(images)
                generated = model.generate(image_features)
            
            # 收集预测和参考
            for i in range(generated.size(0)):
                pred_indices = generated[i].cpu().numpy()
                all_predictions.append(pred_indices)
                all_references.append(texts[i])
            
            pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    
    # 计算指标
    metrics = calculate_metrics_batch(all_predictions, all_references, vocab)
    metrics['loss'] = avg_loss
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='训练医学图像到文本生成模型')
    parser.add_argument('--data_dir', type=str, default='./data', help='数据目录')
    parser.add_argument('--image_dir', type=str, default='./data/images', help='图像目录')
    parser.add_argument('--train_file', type=str, default='./data/train.json', help='训练集JSON文件')
    parser.add_argument('--val_file', type=str, default='./data/val.json', help='验证集JSON文件')
    parser.add_argument('--test_file', type=str, default='./data/test.json', help='测试集JSON文件')
    parser.add_argument('--batch_size', type=int, default=16, help='批次大小')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--embed_dim', type=int, default=512, help='嵌入维度')
    parser.add_argument('--num_heads', type=int, default=8, help='注意力头数')
    parser.add_argument('--num_layers', type=int, default=6, help='Transformer层数')
    parser.add_argument('--max_length', type=int, default=200, help='最大序列长度')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='模型保存目录')
    parser.add_argument('--resume', type=str, default=None, help='恢复训练的检查点路径')
    parser.add_argument('--encoder_trainable', action='store_true', help='是否微调编码器')
    
    args = parser.parse_args()
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 设备（优先使用MPS，然后是CUDA，最后是CPU）
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    print(f'使用设备: {device}')
    
    # 加载数据
    print('加载数据...')
    train_loader, val_loader, test_loader, vocab = get_data_loaders(
        image_dir=args.image_dir,
        train_file=args.train_file,
        val_file=args.val_file,
        test_file=args.test_file,
        batch_size=args.batch_size,
        max_length=args.max_length
    )
    
    print(f'词汇表大小: {len(vocab)}')
    print(f'训练集大小: {len(train_loader.dataset)}')
    print(f'验证集大小: {len(val_loader.dataset)}')
    
    # 创建模型
    model = ImageToTextModel(
        vocab_size=len(vocab),
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        max_seq_length=args.max_length,
        encoder_trainable=args.encoder_trainable
    ).to(device)
    
    print(f'模型参数数量: {sum(p.numel() for p in model.parameters()):,}')
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss(ignore_index=vocab['<PAD>'])
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    # 恢复训练
    start_epoch = 0
    best_bleu = 0.0
    
    if args.resume:
        print(f'从 {args.resume} 恢复训练...')
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_bleu = checkpoint.get('best_bleu', 0.0)
    
    # 保存词汇表
    vocab_path = os.path.join(args.save_dir, 'vocab.json')
    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    print(f'词汇表已保存到: {vocab_path}')
    
    # 训练循环
    print('开始训练...')
    train_losses = []
    val_metrics_history = []
    
    for epoch in range(start_epoch, args.epochs):
        # 训练
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        train_losses.append(train_loss)
        
        # 验证
        val_metrics = validate(model, val_loader, criterion, device, vocab, epoch)
        val_metrics_history.append(val_metrics)
        
        # 学习率调度
        scheduler.step(val_metrics['loss'])
        
        # 打印指标
        print(f'\nEpoch {epoch+1}/{args.epochs}:')
        print(f'  训练损失: {train_loss:.4f}')
        print(f'  验证损失: {val_metrics["loss"]:.4f}')
        print(f'  BLEU分数: {val_metrics["bleu"]:.4f}')
        print(f'  ROUGE-L分数: {val_metrics["rouge_l"]:.4f}')
        
        # 保存最佳模型
        if val_metrics['bleu'] > best_bleu:
            best_bleu = val_metrics['bleu']
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_bleu': best_bleu,
                'vocab': vocab,
                'args': args
            }
            best_model_path = os.path.join(args.save_dir, 'best_model.pth')
            torch.save(checkpoint, best_model_path)
            print(f'  保存最佳模型 (BLEU: {best_bleu:.4f})')
        
        # 定期保存检查点
        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(args.save_dir, f'checkpoint_epoch_{epoch+1}.pth')
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_bleu': best_bleu,
                'vocab': vocab,
                'args': args
            }
            torch.save(checkpoint, checkpoint_path)
    
    print(f'\n训练完成！最佳BLEU分数: {best_bleu:.4f}')
    
    # 保存训练历史
    history = {
        'train_losses': train_losses,
        'val_metrics': val_metrics_history
    }
    history_path = os.path.join(args.save_dir, 'training_history.json')
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)
    print(f'训练历史已保存到: {history_path}')


if __name__ == '__main__':
    main()

