"""
Training Script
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
    """Train one epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')
    for images, captions, texts in pbar:
        images = images.to(device)
        captions = captions.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        output = model(images, captions)  # (seq_len, batch_size, vocab_size)
        
        # Calculate loss (ignore start token)
        output = output[1:].reshape(-1, output.size(-1))  # ((seq_len-1)*batch_size, vocab_size)
        targets = captions[:, 1:].transpose(0, 1).reshape(-1)  # ((seq_len-1)*batch_size)
        
        loss = criterion(output, targets)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    return avg_loss


def validate(model, val_loader, criterion, device, vocab, epoch):
    """Validate"""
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
            
            # Calculate loss
            output = model(images, captions)
            output = output[1:].reshape(-1, output.size(-1))
            targets = captions[:, 1:].transpose(0, 1).reshape(-1)
            loss = criterion(output, targets)
            
            total_loss += loss.item()
            num_batches += 1
            
            # Generate predictions (encode image first)
            with torch.no_grad():
                image_features = model.encoder(images)
                generated = model.generate(image_features)
            
            # Collect predictions and references
            for i in range(generated.size(0)):
                pred_indices = generated[i].cpu().numpy()
                all_predictions.append(pred_indices)
                all_references.append(texts[i])
            
            pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    
    # Calculate metrics
    metrics = calculate_metrics_batch(all_predictions, all_references, vocab)
    metrics['loss'] = avg_loss
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Train medical image to text generation model')
    parser.add_argument('--data_dir', type=str, default='./data', help='Data directory')
    parser.add_argument('--image_dir', type=str, default='./data/images', help='Image directory')
    parser.add_argument('--train_file', type=str, default='./data/train.json', help='Training set JSON file')
    parser.add_argument('--val_file', type=str, default='./data/val.json', help='Validation set JSON file')
    parser.add_argument('--test_file', type=str, default='./data/test.json', help='Test set JSON file')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--embed_dim', type=int, default=512, help='Embedding dimension')
    parser.add_argument('--num_heads', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--num_layers', type=int, default=6, help='Number of Transformer layers')
    parser.add_argument('--max_length', type=int, default=200, help='Maximum sequence length')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Model save directory')
    parser.add_argument('--resume', type=str, default=None, help='Checkpoint path to resume training')
    parser.add_argument('--encoder_trainable', action='store_true', help='Whether to fine-tune encoder')
    
    args = parser.parse_args()
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Device (prefer MPS, then CUDA, finally CPU)
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    print(f'Using device: {device}')
    
    # Load data
    print('Loading data...')
    train_loader, val_loader, test_loader, vocab = get_data_loaders(
        image_dir=args.image_dir,
        train_file=args.train_file,
        val_file=args.val_file,
        test_file=args.test_file,
        batch_size=args.batch_size,
        max_length=args.max_length
    )
    
    print(f'Vocabulary size: {len(vocab)}')
    print(f'Training set size: {len(train_loader.dataset)}')
    print(f'Validation set size: {len(val_loader.dataset)}')
    
    # Create model
    model = ImageToTextModel(
        vocab_size=len(vocab),
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        max_seq_length=args.max_length,
        encoder_trainable=args.encoder_trainable
    ).to(device)
    
    print(f'Number of parameters: {sum(p.numel() for p in model.parameters()):,}')
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=vocab['<PAD>'])
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    # Resume training
    start_epoch = 0
    best_bleu = 0.0
    
    if args.resume:
        print(f'Resuming training from {args.resume}...')
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_bleu = checkpoint.get('best_bleu', 0.0)
    
    # Save vocabulary
    vocab_path = os.path.join(args.save_dir, 'vocab.json')
    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    print(f'Vocabulary saved to: {vocab_path}')
    
    # Training loop
    print('Starting training...')
    train_losses = []
    val_metrics_history = []
    
    for epoch in range(start_epoch, args.epochs):
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        train_losses.append(train_loss)
        
        # Validate
        val_metrics = validate(model, val_loader, criterion, device, vocab, epoch)
        val_metrics_history.append(val_metrics)
        
        # Learning rate scheduling
        scheduler.step(val_metrics['loss'])
        
        # Print metrics
        print(f'\nEpoch {epoch+1}/{args.epochs}:')
        print(f'  Train Loss: {train_loss:.4f}')
        print(f'  Val Loss: {val_metrics["loss"]:.4f}')
        print(f'  BLEU Score: {val_metrics["bleu"]:.4f}')
        print(f'  ROUGE-L Score: {val_metrics["rouge_l"]:.4f}')
        
        # Save best model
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
            print(f'  Saved best model (BLEU: {best_bleu:.4f})')
        
        # Save checkpoint periodically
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
    
    print(f'\nTraining complete! Best BLEU score: {best_bleu:.4f}')
    
    # Save training history
    history = {
        'train_losses': train_losses,
        'val_metrics': val_metrics_history
    }
    history_path = os.path.join(args.save_dir, 'training_history.json')
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)
    print(f'Training history saved to: {history_path}')


if __name__ == '__main__':
    main()
