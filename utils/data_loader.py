"""
Data Loading and Preprocessing Module
For loading IU X-Ray dataset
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
    """Medical Image Dataset"""
    
    def __init__(self, image_dir, report_file, vocab=None, max_length=200, 
                 transform=None, split='train'):
        """
        Args:
            image_dir: Image directory path
            report_file: Report JSON file path
            vocab: Vocabulary (if None, build from data)
            max_length: Maximum sequence length
            transform: Image transform
            split: Dataset split (train/val/test)
        """
        self.image_dir = image_dir
        self.max_length = max_length
        self.transform = transform
        self.split = split
        
        # Load report data
        with open(report_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        # Build vocabulary
        if vocab is None:
            self.vocab = self._build_vocab()
        else:
            self.vocab = vocab
        
        self.vocab_size = len(self.vocab)
        
        # Special tokens
        self.pad_idx = self.vocab['<PAD>']
        self.start_idx = self.vocab['<START>']
        self.end_idx = self.vocab['<END>']
        self.unk_idx = self.vocab['<UNK>']
    
    def _build_vocab(self, min_freq=2):
        """Build vocabulary"""
        # Collect all texts
        all_texts = []
        for item in self.data:
            # Extract report text (may contain multiple fields)
            if isinstance(item, dict):
                text = item.get('report', '') or item.get('findings', '') or item.get('impression', '')
            else:
                text = str(item)
            all_texts.append(text.lower())
        
        # Tokenize and count
        word_counts = Counter()
        for text in all_texts:
            # Simple tokenization (can be improved as needed)
            words = re.findall(r'\b\w+\b', text)
            word_counts.update(words)
        
        # Build vocabulary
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
        """Convert text to index sequence"""
        text = text.lower()
        words = re.findall(r'\b\w+\b', text)
        
        indices = [self.start_idx]
        for word in words:
            indices.append(self.vocab.get(word, self.unk_idx))
        indices.append(self.end_idx)
        
        # Pad or truncate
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
        
        # Get image path
        if isinstance(item, dict):
            image_path = item.get('image_path', '')
            text = item.get('report', '') or item.get('findings', '') or item.get('impression', '')
        else:
            image_path = str(item)
            text = ''
        
        # Load image
        image_path = os.path.join(self.image_dir, image_path)
        try:
            image = Image.open(image_path).convert('RGB')
        except:
            # If image doesn't exist, return black image
            image = Image.new('RGB', (224, 224), color='black')
        
        # Apply transform
        if self.transform:
            image = self.transform(image)
        
        # Convert text
        text_indices = self._text_to_indices(text)
        
        return image, text_indices, text


def get_data_loaders(image_dir, train_file, val_file, test_file=None,
                     batch_size=32, max_length=200, num_workers=4):
    """
    Get data loaders
    Args:
        image_dir: Image directory
        train_file: Training set JSON file
        val_file: Validation set JSON file
        test_file: Test set JSON file (optional)
        batch_size: Batch size
        max_length: Maximum sequence length
        num_workers: Number of data loading workers
    Returns:
        train_loader, val_loader, test_loader, vocab
    """
    # Image transforms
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
    
    # Create dataset (build vocabulary from training set first)
    train_dataset = MedicalImageDataset(
        image_dir=image_dir,
        report_file=train_file,
        vocab=None,
        max_length=max_length,
        transform=train_transform,
        split='train'
    )
    
    vocab = train_dataset.vocab
    
    # Validation and test sets use the same vocabulary
    val_dataset = MedicalImageDataset(
        image_dir=image_dir,
        report_file=val_file,
        vocab=vocab,
        max_length=max_length,
        transform=val_transform,
        split='val'
    )
    
    # Check if using MPS (MPS doesn't support pin_memory)
    import torch
    use_pin_memory = not (torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False)
    
    # Data loaders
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
