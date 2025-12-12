"""
Evaluation Script
"""
import os
import torch
import argparse
import json
from tqdm import tqdm
from PIL import Image
import torchvision.transforms as transforms

from models.model import ImageToTextModel
from utils.data_loader import MedicalImageDataset, get_data_loaders
from utils.metrics import calculate_metrics_batch, indices_to_text


def evaluate_model(model, test_loader, device, vocab, save_results=False, output_dir='./results'):
    """Evaluate the model"""
    model.eval()
    
    all_predictions = []
    all_references = []
    all_images = []
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Evaluating')
        for images, captions, texts in pbar:
            images = images.to(device)
            
            # Generate predictions (encode image first, use sampling strategy to avoid repetition)
            with torch.no_grad():
                image_features = model.encoder(images)
                generated = model.generate(image_features, temperature=0.7, top_k=40, repetition_penalty=1.5)
            
            # Collect results
            for i in range(generated.size(0)):
                pred_indices = generated[i].cpu().numpy()
                all_predictions.append(pred_indices)
                all_references.append(texts[i])
    
    # Calculate metrics
    metrics = calculate_metrics_batch(all_predictions, all_references, vocab)
    
    # Print results
    avg_bleu = sum(metrics["bleu_scores"]) / len(metrics["bleu_scores"])
    avg_rouge = sum(metrics["rouge_scores"]) / len(metrics["rouge_scores"])
    
    print('\n=== Evaluation Results ===')
    print(f'BLEU Score: {metrics["bleu"]:.6f}')
    print(f'ROUGE-L Score: {metrics["rouge_l"]:.6f}')
    print(f'\nAverage BLEU Score: {avg_bleu:.6f}')
    print(f'Average ROUGE-L Score: {avg_rouge:.6f}')
    print(f'\nMax BLEU Score: {max(metrics["bleu_scores"]):.6f}')
    print(f'Max ROUGE-L Score: {max(metrics["rouge_scores"]):.6f}')
    
    # Show some examples
    print('\n=== Example Results ===')
    for i in range(min(5, len(all_predictions))):
        print(f'\nExample {i+1}:')
        print(f'Reference: {all_references[i]}')
        print(f'Prediction: {metrics["predictions"][i]}')
        print(f'BLEU: {metrics["bleu_scores"][i]:.6f}, ROUGE-L: {metrics["rouge_scores"][i]:.6f}')
    
    # Save results
    if save_results:
        os.makedirs(output_dir, exist_ok=True)
        
        results = {
            'metrics': {
                'bleu': metrics['bleu'],
                'rouge_l': metrics['rouge_l'],
                'avg_bleu': sum(metrics['bleu_scores']) / len(metrics['bleu_scores']),
                'avg_rouge_l': sum(metrics['rouge_scores']) / len(metrics['rouge_scores'])
            },
            'predictions': [
                {
                    'reference': ref,
                    'prediction': pred,
                    'bleu': bleu,
                    'rouge_l': rouge
                }
                for ref, pred, bleu, rouge in zip(
                    all_references,
                    metrics['predictions'],
                    metrics['bleu_scores'],
                    metrics['rouge_scores']
                )
            ]
        }
        
        results_path = os.path.join(output_dir, 'evaluation_results.json')
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f'\nResults saved to: {results_path}')
    
    return metrics


def predict_single_image(model, image_path, vocab, device, transform=None):
    """Predict for a single image"""
    if transform is None:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    # Load image
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Generate prediction (use sampling strategy to avoid repetition)
    model.eval()
    with torch.no_grad():
        image_features = model.encoder(image_tensor)
        generated = model.generate(image_features, temperature=0.7, top_k=40, repetition_penalty=1.5)
        pred_text = indices_to_text(generated[0].cpu().numpy(), vocab)
    
    return pred_text


def main():
    parser = argparse.ArgumentParser(description='Evaluate medical image to text generation model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Model checkpoint path')
    parser.add_argument('--data_dir', type=str, default='./data', help='Data directory')
    parser.add_argument('--image_dir', type=str, default='./data/images', help='Image directory')
    parser.add_argument('--test_file', type=str, default='./data/test.json', help='Test set JSON file')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--save_results', action='store_true', help='Whether to save results')
    parser.add_argument('--output_dir', type=str, default='./results', help='Results output directory')
    parser.add_argument('--single_image', type=str, default=None, help='Single image path (for individual prediction)')
    
    args = parser.parse_args()
    
    # Device (prefer MPS, then CUDA, finally CPU)
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    print(f'Using device: {device}')
    
    # Load checkpoint
    print(f'Loading model from: {args.checkpoint}')
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    
    vocab = checkpoint['vocab']
    model_args = checkpoint.get('args', None)
    
    # Create model
    if model_args:
        embed_dim = model_args.embed_dim
        num_heads = model_args.num_heads
        num_layers = model_args.num_layers
        max_length = model_args.max_length
    else:
        # Default parameters
        embed_dim = 512
        num_heads = 8
        num_layers = 6
        max_length = 200
    
    model = ImageToTextModel(
        vocab_size=len(vocab),
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        max_seq_length=max_length
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    print('Model loaded successfully')
    
    # Single image prediction
    if args.single_image:
        print(f'\nPredicting for image: {args.single_image}')
        pred_text = predict_single_image(model, args.single_image, vocab, device)
        print(f'Generated report: {pred_text}')
        return
    
    # Evaluate test set
    if not os.path.exists(args.test_file):
        print(f'Warning: Test set file {args.test_file} does not exist, skipping evaluation')
        return
    
    # Load test data
    from utils.data_loader import MedicalImageDataset
    import torchvision.transforms as transforms
    
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    test_dataset = MedicalImageDataset(
        image_dir=args.image_dir,
        report_file=args.test_file,
        vocab=vocab,
        max_length=max_length,
        transform=test_transform,
        split='test'
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4
    )
    
    print(f'Test set size: {len(test_dataset)}')
    
    # Evaluate
    metrics = evaluate_model(
        model, test_loader, device, vocab,
        save_results=args.save_results,
        output_dir=args.output_dir
    )


if __name__ == '__main__':
    main()
