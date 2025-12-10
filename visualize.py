"""
可视化训练结果和模型预测
"""
import os
import json
import argparse
import matplotlib.pyplot as plt
import numpy as np


def plot_training_history(history_file, output_dir='./plots'):
    """绘制训练历史"""
    with open(history_file, 'r', encoding='utf-8') as f:
        history = json.load(f)
    
    os.makedirs(output_dir, exist_ok=True)
    
    train_losses = history['train_losses']
    val_metrics = history['val_metrics']
    
    epochs = range(1, len(train_losses) + 1)
    val_losses = [m['loss'] for m in val_metrics]
    val_bleus = [m['bleu'] for m in val_metrics]
    val_rouges = [m['rouge_l'] for m in val_metrics]
    
    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 损失曲线
    axes[0, 0].plot(epochs, train_losses, 'b-', label='训练损失', linewidth=2)
    axes[0, 0].plot(epochs, val_losses, 'r-', label='验证损失', linewidth=2)
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Loss', fontsize=12)
    axes[0, 0].set_title('训练和验证损失', fontsize=14, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # BLEU分数
    axes[0, 1].plot(epochs, val_bleus, 'g-', label='BLEU分数', linewidth=2)
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('BLEU Score', fontsize=12)
    axes[0, 1].set_title('验证集BLEU分数', fontsize=14, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # ROUGE-L分数
    axes[1, 0].plot(epochs, val_rouges, 'm-', label='ROUGE-L分数', linewidth=2)
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('ROUGE-L Score', fontsize=12)
    axes[1, 0].set_title('验证集ROUGE-L分数', fontsize=14, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 综合指标
    axes[1, 1].plot(epochs, val_bleus, 'g-', label='BLEU', linewidth=2)
    axes[1, 1].plot(epochs, val_rouges, 'm-', label='ROUGE-L', linewidth=2)
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('Score', fontsize=12)
    axes[1, 1].set_title('验证集评估指标', fontsize=14, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, 'training_history.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f'训练历史图表已保存到: {output_file}')
    
    # 显示最佳结果
    best_bleu_idx = np.argmax(val_bleus)
    best_rouge_idx = np.argmax(val_rouges)
    
    print(f'\n最佳结果:')
    print(f'  最佳BLEU: {val_bleus[best_bleu_idx]:.4f} (Epoch {best_bleu_idx + 1})')
    print(f'  最佳ROUGE-L: {val_rouges[best_rouge_idx]:.4f} (Epoch {best_rouge_idx + 1})')
    print(f'  最低验证损失: {min(val_losses):.4f} (Epoch {val_losses.index(min(val_losses)) + 1})')


def plot_evaluation_results(results_file, output_dir='./plots'):
    """绘制评估结果"""
    with open(results_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    os.makedirs(output_dir, exist_ok=True)
    
    predictions = results['predictions']
    bleu_scores = [p['bleu'] for p in predictions]
    rouge_scores = [p['rouge_l'] for p in predictions]
    
    # 创建图表
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # BLEU分数分布
    axes[0].hist(bleu_scores, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0].axvline(np.mean(bleu_scores), color='red', linestyle='--', 
                    linewidth=2, label=f'平均值: {np.mean(bleu_scores):.4f}')
    axes[0].set_xlabel('BLEU分数', fontsize=12)
    axes[0].set_ylabel('频数', fontsize=12)
    axes[0].set_title('BLEU分数分布', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # ROUGE-L分数分布
    axes[1].hist(rouge_scores, bins=20, color='lightcoral', edgecolor='black', alpha=0.7)
    axes[1].axvline(np.mean(rouge_scores), color='blue', linestyle='--', 
                    linewidth=2, label=f'平均值: {np.mean(rouge_scores):.4f}')
    axes[1].set_xlabel('ROUGE-L分数', fontsize=12)
    axes[1].set_ylabel('频数', fontsize=12)
    axes[1].set_title('ROUGE-L分数分布', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, 'evaluation_results.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f'评估结果图表已保存到: {output_file}')
    
    # 打印统计信息
    print(f'\n评估统计:')
    print(f'  平均BLEU: {np.mean(bleu_scores):.4f} ± {np.std(bleu_scores):.4f}')
    print(f'  平均ROUGE-L: {np.mean(rouge_scores):.4f} ± {np.std(rouge_scores):.4f}')
    print(f'  最高BLEU: {max(bleu_scores):.4f}')
    print(f'  最高ROUGE-L: {max(rouge_scores):.4f}')


def main():
    parser = argparse.ArgumentParser(description='可视化训练和评估结果')
    parser.add_argument('--history_file', type=str, default='./checkpoints/training_history.json',
                       help='训练历史JSON文件')
    parser.add_argument('--results_file', type=str, default='./results/evaluation_results.json',
                       help='评估结果JSON文件')
    parser.add_argument('--output_dir', type=str, default='./plots',
                       help='图表输出目录')
    parser.add_argument('--plot_history', action='store_true',
                       help='绘制训练历史')
    parser.add_argument('--plot_results', action='store_true',
                       help='绘制评估结果')
    
    args = parser.parse_args()
    
    if args.plot_history and os.path.exists(args.history_file):
        plot_training_history(args.history_file, args.output_dir)
    
    if args.plot_results and os.path.exists(args.results_file):
        plot_evaluation_results(args.results_file, args.output_dir)
    
    if not args.plot_history and not args.plot_results:
        # 默认都绘制
        if os.path.exists(args.history_file):
            plot_training_history(args.history_file, args.output_dir)
        if os.path.exists(args.results_file):
            plot_evaluation_results(args.results_file, args.output_dir)


if __name__ == '__main__':
    main()

