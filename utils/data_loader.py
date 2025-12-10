"""
数据加载和预处理模块
用于加载IU X-Ray数据集
"""
import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
from collections import Counter
import re


class MedicalImageDataset(Dataset):
    """医学图像数据集"""
    
    def __init__(self, image_dir, report_file, vocab=None, max_length=200, 
                 transform=None, split='train'):
        """
        Args:
            image_dir: 图像目录路径
            report_file: 报告JSON文件路径
            vocab: 词汇表（如果为None则从数据构建）
            max_length: 最大序列长度
            transform: 图像变换
            split: 数据集分割（train/val/test）
        """
        self.image_dir = image_dir
        self.max_length = max_length
        self.transform = transform
        self.split = split
        
        # 加载报告数据
        with open(report_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        # 构建词汇表
        if vocab is None:
            self.vocab = self._build_vocab()
        else:
            self.vocab = vocab
        
        self.vocab_size = len(self.vocab)
        
        # 特殊标记
        self.pad_idx = self.vocab['<PAD>']
        self.start_idx = self.vocab['<START>']
        self.end_idx = self.vocab['<END>']
        self.unk_idx = self.vocab['<UNK>']
    
    def _build_vocab(self, min_freq=2):
        """构建词汇表"""
        # 收集所有文本
        all_texts = []
        for item in self.data:
            # 提取报告文本（可能包含多个字段）
            if isinstance(item, dict):
                text = item.get('report', '') or item.get('findings', '') or item.get('impression', '')
            else:
                text = str(item)
            all_texts.append(text.lower())
        
        # 分词和统计
        word_counts = Counter()
        for text in all_texts:
            # 简单的分词（可以根据需要改进）
            words = re.findall(r'\b\w+\b', text)
            word_counts.update(words)
        
        # 构建词汇表
        vocab = {
            '<PAD>': 0,
            '<START>': 1,
            '<END>': 2,
            '<UNK>': 3
        }
        
        idx = len(vocab)
        for word, count in word_counts.items():
            if count >= min_freq:
                vocab[word] = idx
                idx += 1
        
        return vocab
    
    def _text_to_indices(self, text):
        """将文本转换为索引序列"""
        text = text.lower()
        words = re.findall(r'\b\w+\b', text)
        
        indices = [self.start_idx]
        for word in words:
            indices.append(self.vocab.get(word, self.unk_idx))
        indices.append(self.end_idx)
        
        # 填充或截断
        if len(indices) > self.max_length:
            indices = indices[:self.max_length]
            indices[-1] = self.end_idx
        else:
            indices.extend([self.pad_idx] * (self.max_length - len(indices)))
        
        return torch.tensor(indices, dtype=torch.long)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 获取图像路径
        if isinstance(item, dict):
            image_path = item.get('image_path', '')
            text = item.get('report', '') or item.get('findings', '') or item.get('impression', '')
        else:
            image_path = str(item)
            text = ''
        
        # 加载图像
        image_path = os.path.join(self.image_dir, image_path)
        try:
            image = Image.open(image_path).convert('RGB')
        except:
            # 如果图像不存在，返回黑色图像
            image = Image.new('RGB', (224, 224), color='black')
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        # 转换文本
        text_indices = self._text_to_indices(text)
        
        return image, text_indices, text


def get_data_loaders(image_dir, train_file, val_file, test_file=None,
                     batch_size=32, max_length=200, num_workers=4):
    """
    获取数据加载器
    Args:
        image_dir: 图像目录
        train_file: 训练集JSON文件
        val_file: 验证集JSON文件
        test_file: 测试集JSON文件（可选）
        batch_size: 批次大小
        max_length: 最大序列长度
        num_workers: 数据加载线程数
    Returns:
        train_loader, val_loader, test_loader, vocab
    """
    # 图像变换
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # 创建数据集（先构建训练集词汇表）
    train_dataset = MedicalImageDataset(
        image_dir=image_dir,
        report_file=train_file,
        vocab=None,
        max_length=max_length,
        transform=train_transform,
        split='train'
    )
    
    vocab = train_dataset.vocab
    
    # 验证集和测试集使用相同的词汇表
    val_dataset = MedicalImageDataset(
        image_dir=image_dir,
        report_file=val_file,
        vocab=vocab,
        max_length=max_length,
        transform=val_transform,
        split='val'
    )
    
    # 检查是否使用MPS（MPS不支持pin_memory）
    import torch
    use_pin_memory = not (torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False)
    
    # 数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory
    )
    
    test_loader = None
    if test_file and os.path.exists(test_file):
        test_dataset = MedicalImageDataset(
            image_dir=image_dir,
            report_file=test_file,
            vocab=vocab,
            max_length=max_length,
            transform=val_transform,
            split='test'
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_pin_memory
        )
    
    return train_loader, val_loader, test_loader, vocab

