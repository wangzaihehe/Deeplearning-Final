"""
数据准备脚本
帮助将IU X-Ray数据集转换为项目所需的JSON格式

注意：这个脚本是一个示例，您需要根据实际数据集格式进行调整
"""
import os
import json
import argparse
from pathlib import Path


def prepare_iu_xray_data(data_dir, output_dir, train_ratio=0.7, val_ratio=0.15):
    """
    准备IU X-Ray数据集
    
    注意：这是一个示例函数，您需要根据实际数据集格式进行修改
    
    Args:
        data_dir: 原始数据目录
        output_dir: 输出目录
        train_ratio: 训练集比例
        val_ratio: 验证集比例
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 这里需要根据实际数据集格式进行修改
    # 示例：假设数据在data_dir目录下，包含图像和报告文件
    
    print("=" * 50)
    print("数据准备脚本")
    print("=" * 50)
    print("\n这个脚本需要根据您的实际数据集格式进行修改。")
    print("\n请参考以下步骤：")
    print("1. 从 https://openi.nlm.nih.gov/ 下载IU X-Ray数据集")
    print("2. 了解数据集的目录结构和文件格式")
    print("3. 修改此脚本以匹配您的数据格式")
    print("4. 运行脚本生成train.json, val.json, test.json")
    print("\n期望的JSON格式：")
    print("""
[
  {
    "image_path": "images/image1.png",
    "report": "Frontal chest X-ray showing cardiomegaly with pulmonary edema."
  },
  {
    "image_path": "images/image2.png",
    "report": "Normal chest X-ray."
  }
]
    """)
    
    # 示例代码框架（需要根据实际情况修改）
    data_list = []
    
    # TODO: 读取实际数据文件
    # 例如：
    # - 如果数据是XML格式，使用xml.etree.ElementTree解析
    # - 如果数据是CSV格式，使用pandas读取
    # - 如果数据是其他格式，相应调整
    
    # 示例：遍历图像目录
    image_dir = os.path.join(data_dir, 'images')
    if os.path.exists(image_dir):
        image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"\n找到 {len(image_files)} 张图像")
        
        # TODO: 匹配对应的报告文本
        # 这里需要根据实际数据格式进行匹配
    
    # 分割数据集
    total = len(data_list)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    
    train_data = data_list[:train_size]
    val_data = data_list[train_size:train_size + val_size]
    test_data = data_list[train_size + val_size:]
    
    # 保存JSON文件
    train_file = os.path.join(output_dir, 'train.json')
    val_file = os.path.join(output_dir, 'val.json')
    test_file = os.path.join(output_dir, 'test.json')
    
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    print(f"训练集已保存: {train_file} ({len(train_data)} 条)")
    
    with open(val_file, 'w', encoding='utf-8') as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)
    print(f"验证集已保存: {val_file} ({len(val_data)} 条)")
    
    with open(test_file, 'w', encoding='utf-8') as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)
    print(f"测试集已保存: {test_file} ({len(test_data)} 条)")
    
    print("\n数据准备完成！")


def create_sample_data(output_dir):
    """创建示例数据用于测试"""
    os.makedirs(output_dir, exist_ok=True)
    
    sample_data = [
        {
            "image_path": "sample1.png",
            "report": "Frontal chest X-ray showing cardiomegaly with pulmonary edema."
        },
        {
            "image_path": "sample2.png",
            "report": "Normal chest X-ray with no acute findings."
        },
        {
            "image_path": "sample3.png",
            "report": "Chest X-ray demonstrates clear lung fields bilaterally."
        }
    ]
    
    # 保存为训练、验证、测试集（仅用于测试）
    train_file = os.path.join(output_dir, 'train.json')
    val_file = os.path.join(output_dir, 'val.json')
    test_file = os.path.join(output_dir, 'test.json')
    
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(sample_data, f, ensure_ascii=False, indent=2)
    
    with open(val_file, 'w', encoding='utf-8') as f:
        json.dump(sample_data[:1], f, ensure_ascii=False, indent=2)
    
    with open(test_file, 'w', encoding='utf-8') as f:
        json.dump(sample_data[:1], f, ensure_ascii=False, indent=2)
    
    print(f"示例数据已创建在: {output_dir}")
    print("注意：这只是示例数据，实际使用时需要替换为真实数据")


def main():
    parser = argparse.ArgumentParser(description='准备IU X-Ray数据集')
    parser.add_argument('--data_dir', type=str, default='./raw_data', 
                       help='原始数据目录')
    parser.add_argument('--output_dir', type=str, default='./data',
                       help='输出目录')
    parser.add_argument('--train_ratio', type=float, default=0.7,
                       help='训练集比例')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                       help='验证集比例')
    parser.add_argument('--create_sample', action='store_true',
                       help='创建示例数据用于测试')
    
    args = parser.parse_args()
    
    if args.create_sample:
        create_sample_data(args.output_dir)
    else:
        prepare_iu_xray_data(
            args.data_dir,
            args.output_dir,
            args.train_ratio,
            args.val_ratio
        )


if __name__ == '__main__':
    main()

