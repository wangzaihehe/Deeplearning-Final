"""
处理IU X-Ray数据集
将PNG图像和XML报告匹配并转换为JSON格式
"""
import os
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import random

try:
    from tqdm import tqdm
except ImportError:
    # 如果没有tqdm，使用简单的进度显示
    def tqdm(iterable, desc=""):
        print(f"{desc}...")
        return iterable


def parse_xml_report(xml_file):
    """
    解析XML报告文件，提取文本内容
    Args:
        xml_file: XML文件路径
    Returns:
        dict: 包含报告信息的字典
    """
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        # 提取ID
        u_id = root.find('.//uId')
        u_id_text = u_id.get('id') if u_id is not None else None
        
        # 提取报告文本
        findings = ""
        impression = ""
        indication = ""
        comparison = ""
        
        for abstract_text in root.findall('.//AbstractText'):
            label = abstract_text.get('Label', '')
            text = abstract_text.text if abstract_text.text else ""
            
            if label == 'FINDINGS':
                findings = text
            elif label == 'IMPRESSION':
                impression = text
            elif label == 'INDICATION':
                indication = text
            elif label == 'COMPARISON':
                comparison = text
        
        # 组合报告文本（优先使用FINDINGS和IMPRESSION）
        report_parts = []
        if findings:
            report_parts.append(f"Findings: {findings}")
        if impression:
            report_parts.append(f"Impression: {impression}")
        if indication and not findings and not impression:
            report_parts.append(f"Indication: {indication}")
        
        full_report = " ".join(report_parts) if report_parts else ""
        
        return {
            'id': u_id_text,
            'findings': findings,
            'impression': impression,
            'indication': indication,
            'comparison': comparison,
            'full_report': full_report
        }
    except Exception as e:
        print(f"解析XML文件 {xml_file} 时出错: {e}")
        return None


def find_matching_images(image_dir, report_id):
    """
    根据报告ID查找匹配的图像文件
    Args:
        image_dir: 图像目录
        report_id: 报告ID（如 "CXR1"）
    Returns:
        list: 匹配的图像文件路径列表
    """
    matching_images = []
    
    if report_id is None:
        return matching_images
    
    # 图像文件名格式通常是: CXR1_IM-0001-1001.png
    # 报告ID格式通常是: CXR1
    # 需要匹配以报告ID开头的图像
    
    image_dir = Path(image_dir)
    if not image_dir.exists():
        return matching_images
    
    # 查找所有匹配的图像
    pattern = f"{report_id}_*.png"
    for img_file in image_dir.glob(pattern):
        matching_images.append(img_file.name)
    
    return matching_images


def process_dataset(image_dir, report_dir, output_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    处理整个数据集
    Args:
        image_dir: PNG图像目录
        report_dir: XML报告目录
        output_dir: 输出目录
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
    """
    print("=" * 60)
    print("处理IU X-Ray数据集")
    print("=" * 60)
    
    image_dir = Path(image_dir)
    report_dir = Path(report_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建图像目录（如果需要）
    images_output_dir = output_dir / 'images'
    images_output_dir.mkdir(exist_ok=True)
    
    # 收集所有报告文件
    xml_files = list(report_dir.glob('*.xml'))
    print(f"\n找到 {len(xml_files)} 个XML报告文件")
    
    # 解析所有报告
    print("\n解析XML报告文件...")
    reports_data = {}
    for xml_file in tqdm(xml_files, desc="解析报告"):
        report_info = parse_xml_report(xml_file)
        if report_info and report_info['id']:
            reports_data[report_info['id']] = report_info
    
    print(f"成功解析 {len(reports_data)} 个报告")
    
    # 匹配图像和报告
    print("\n匹配图像和报告...")
    matched_data = []
    unmatched_images = []
    
    # 首先处理有报告匹配的图像
    for report_id, report_info in tqdm(reports_data.items(), desc="匹配数据"):
        images = find_matching_images(image_dir, report_id)
        
        if images:
            for img_name in images:
                matched_data.append({
                    'image_path': f"images/{img_name}",
                    'report': report_info['full_report'],
                    'findings': report_info['findings'],
                    'impression': report_info['impression'],
                    'report_id': report_id
                })
        else:
            # 如果没有匹配的图像，仍然保留报告（可能图像在其他位置）
            if report_info['full_report']:
                matched_data.append({
                    'image_path': None,  # 标记为无图像
                    'report': report_info['full_report'],
                    'findings': report_info['findings'],
                    'impression': report_info['impression'],
                    'report_id': report_id
                })
    
    # 过滤掉没有图像的数据
    matched_data = [item for item in matched_data if item['image_path'] is not None]
    
    print(f"\n成功匹配 {len(matched_data)} 个图像-报告对")
    
    # 检查图像文件是否存在
    print("\n验证图像文件...")
    valid_data = []
    for item in tqdm(matched_data, desc="验证图像"):
        img_path = image_dir / item['image_path'].replace('images/', '')
        if img_path.exists():
            valid_data.append(item)
        else:
            print(f"警告: 图像文件不存在: {img_path}")
    
    print(f"有效数据: {len(valid_data)} 条")
    
    # 随机打乱数据
    random.shuffle(valid_data)
    
    # 划分数据集
    total = len(valid_data)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    
    train_data = valid_data[:train_size]
    val_data = valid_data[train_size:train_size + val_size]
    test_data = valid_data[train_size + val_size:]
    
    print(f"\n数据集划分:")
    print(f"  训练集: {len(train_data)} 条 ({len(train_data)/total*100:.1f}%)")
    print(f"  验证集: {len(val_data)} 条 ({len(val_data)/total*100:.1f}%)")
    print(f"  测试集: {len(test_data)} 条 ({len(test_data)/total*100:.1f}%)")
    
    # 保存JSON文件（只保留必要字段）
    train_json = []
    val_json = []
    test_json = []
    
    for item in train_data:
        train_json.append({
            'image_path': item['image_path'],
            'report': item['report']
        })
    
    for item in val_data:
        val_json.append({
            'image_path': item['image_path'],
            'report': item['report']
        })
    
    for item in test_data:
        test_json.append({
            'image_path': item['image_path'],
            'report': item['report']
        })
    
    # 保存文件
    train_file = output_dir / 'train.json'
    val_file = output_dir / 'val.json'
    test_file = output_dir / 'test.json'
    
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(train_json, f, ensure_ascii=False, indent=2)
    print(f"\n训练集已保存: {train_file}")
    
    with open(val_file, 'w', encoding='utf-8') as f:
        json.dump(val_json, f, ensure_ascii=False, indent=2)
    print(f"验证集已保存: {val_file}")
    
    with open(test_file, 'w', encoding='utf-8') as f:
        json.dump(test_json, f, ensure_ascii=False, indent=2)
    print(f"测试集已保存: {test_file}")
    
    # 复制图像文件到输出目录（可选，如果不想复制可以注释掉）
    print("\n复制图像文件到输出目录...")
    print("（如果图像已经在正确位置，可以跳过此步骤）")
    
    # 显示一些示例
    print("\n示例数据:")
    if train_json:
        print(f"\n训练集示例:")
        print(f"  图像: {train_json[0]['image_path']}")
        print(f"  报告: {train_json[0]['report'][:100]}...")
    
    print("\n" + "=" * 60)
    print("数据处理完成！")
    print("=" * 60)
    print(f"\n下一步:")
    print(f"1. 确保图像文件在: {images_output_dir}")
    print(f"2. 或者修改JSON中的image_path指向实际图像位置")
    print(f"3. 开始训练: python train.py --image_dir {images_output_dir} --train_file {train_file} --val_file {val_file}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='处理IU X-Ray数据集')
    parser.add_argument('--image_dir', type=str, 
                       default='/Users/wangzai/Downloads/NLMCXR_png',
                       help='PNG图像目录')
    parser.add_argument('--report_dir', type=str,
                       default='/Users/wangzai/Downloads/ecgen-radiology',
                       help='XML报告目录')
    parser.add_argument('--output_dir', type=str,
                       default='./data',
                       help='输出目录')
    parser.add_argument('--train_ratio', type=float, default=0.7,
                       help='训练集比例')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                       help='验证集比例')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    
    args = parser.parse_args()
    
    # 设置随机种子
    random.seed(args.seed)
    
    # 处理数据集
    process_dataset(
        image_dir=args.image_dir,
        report_dir=args.report_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=1.0 - args.train_ratio - args.val_ratio
    )


if __name__ == '__main__':
    main()

