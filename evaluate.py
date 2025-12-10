"""
评估脚本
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
    """评估模型"""
    model.eval()
    
    all_predictions = []
    all_references = []
    all_images = []
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc='评估中')
        for images, captions, texts in pbar:
            images = images.to(device)
            
            # 生成预测（先编码图像）
            with torch.no_grad():
                image_features = model.encoder(images)
                generated = model.generate(image_features)
            
            # 收集结果
            for i in range(generated.size(0)):
                pred_indices = generated[i].cpu().numpy()
                all_predictions.append(pred_indices)
                all_references.append(texts[i])
    
    # 计算指标
    metrics = calculate_metrics_batch(all_predictions, all_references, vocab)
    
    # 打印结果
    print('\n=== 评估结果 ===')
    print(f'BLEU分数: {metrics["bleu"]:.4f}')
    print(f'ROUGE-L分数: {metrics["rouge_l"]:.4f}')
    print(f'\n平均BLEU分数: {sum(metrics["bleu_scores"]) / len(metrics["bleu_scores"]):.4f}')
    print(f'平均ROUGE-L分数: {sum(metrics["rouge_scores"]) / len(metrics["rouge_scores"]):.4f}')
    
    # 显示一些示例
    print('\n=== 示例结果 ===')
    for i in range(min(5, len(all_predictions))):
        print(f'\n示例 {i+1}:')
        print(f'参考: {all_references[i]}')
        print(f'预测: {metrics["predictions"][i]}')
        print(f'BLEU: {metrics["bleu_scores"][i]:.4f}')
    
    # 保存结果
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
        print(f'\n结果已保存到: {results_path}')
    
    return metrics


def predict_single_image(model, image_path, vocab, device, transform=None):
    """对单张图像进行预测"""
    if transform is None:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    # 加载图像
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # 生成预测
    model.eval()
    with torch.no_grad():
        image_features = model.encoder(image_tensor)
        generated = model.generate(image_features)
        pred_text = indices_to_text(generated[0].cpu().numpy(), vocab)
    
    return pred_text


def main():
    parser = argparse.ArgumentParser(description='评估医学图像到文本生成模型')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--data_dir', type=str, default='./data', help='数据目录')
    parser.add_argument('--image_dir', type=str, default='./data/images', help='图像目录')
    parser.add_argument('--test_file', type=str, default='./data/test.json', help='测试集JSON文件')
    parser.add_argument('--batch_size', type=int, default=16, help='批次大小')
    parser.add_argument('--save_results', action='store_true', help='是否保存结果')
    parser.add_argument('--output_dir', type=str, default='./results', help='结果保存目录')
    parser.add_argument('--single_image', type=str, default=None, help='单张图像路径（用于单独预测）')
    
    args = parser.parse_args()
    
    # 设备（优先使用MPS，然后是CUDA，最后是CPU）
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    print(f'使用设备: {device}')
    
    # 加载检查点
    print(f'加载模型从: {args.checkpoint}')
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    vocab = checkpoint['vocab']
    model_args = checkpoint.get('args', None)
    
    # 创建模型
    if model_args:
        embed_dim = model_args.embed_dim
        num_heads = model_args.num_heads
        num_layers = model_args.num_layers
        max_length = model_args.max_length
    else:
        # 默认参数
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
    print('模型加载完成')
    
    # 单张图像预测
    if args.single_image:
        print(f'\n预测图像: {args.single_image}')
        pred_text = predict_single_image(model, args.single_image, vocab, device)
        print(f'生成的报告: {pred_text}')
        return
    
    # 评估测试集
    if not os.path.exists(args.test_file):
        print(f'警告: 测试集文件 {args.test_file} 不存在，跳过评估')
        return
    
    # 加载测试数据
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
    
    print(f'测试集大小: {len(test_dataset)}')
    
    # 评估
    metrics = evaluate_model(
        model, test_loader, device, vocab,
        save_results=args.save_results,
        output_dir=args.output_dir
    )


if __name__ == '__main__':
    main()

