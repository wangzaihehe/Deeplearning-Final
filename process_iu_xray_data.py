"""
Process IU X-Ray Dataset
Match PNG images with XML reports and convert to JSON format
"""
import os
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import random

try:
    from tqdm import tqdm
except ImportError:
    # If tqdm is not available, use simple progress display
    def tqdm(iterable, desc=""):
        print(f"{desc}...")
        return iterable


def parse_xml_report(xml_file):
    """
    Parse XML report file, extract text content
    Args:
        xml_file: XML file path
    Returns:
        dict: Dictionary containing report information
    """
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        # Extract ID
        u_id = root.find('.//uId')
        u_id_text = u_id.get('id') if u_id is not None else None
        
        # Extract report text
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
        
        # Combine report text (prefer FINDINGS and IMPRESSION)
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
        print(f"Error parsing XML file {xml_file}: {e}")
        return None


def find_matching_images(image_dir, report_id):
    """
    Find matching image files by report ID
    Args:
        image_dir: Image directory
        report_id: Report ID (e.g., "CXR1")
    Returns:
        list: List of matching image file paths
    """
    matching_images = []
    
    if report_id is None:
        return matching_images
    
    # Image filename format is usually: CXR1_IM-0001-1001.png
    # Report ID format is usually: CXR1
    # Need to match images starting with report ID
    
    image_dir = Path(image_dir)
    if not image_dir.exists():
        return matching_images
    
    # Find all matching images
    pattern = f"{report_id}_*.png"
    for img_file in image_dir.glob(pattern):
        matching_images.append(img_file.name)
    
    return matching_images


def process_dataset(image_dir, report_dir, output_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Process the entire dataset
    Args:
        image_dir: PNG image directory
        report_dir: XML report directory
        output_dir: Output directory
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
    """
    print("=" * 60)
    print("Processing IU X-Ray Dataset")
    print("=" * 60)
    
    image_dir = Path(image_dir)
    report_dir = Path(report_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create image directory (if needed)
    images_output_dir = output_dir / 'images'
    images_output_dir.mkdir(exist_ok=True)
    
    # Collect all report files
    xml_files = list(report_dir.glob('*.xml'))
    print(f"\nFound {len(xml_files)} XML report files")
    
    # Parse all reports
    print("\nParsing XML report files...")
    reports_data = {}
    for xml_file in tqdm(xml_files, desc="Parsing reports"):
        report_info = parse_xml_report(xml_file)
        if report_info and report_info['id']:
            reports_data[report_info['id']] = report_info
    
    print(f"Successfully parsed {len(reports_data)} reports")
    
    # Match images and reports
    print("\nMatching images and reports...")
    matched_data = []
    unmatched_images = []
    
    # First process images with matching reports
    for report_id, report_info in tqdm(reports_data.items(), desc="Matching data"):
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
            # If no matching image, still keep the report (image may be elsewhere)
            if report_info['full_report']:
                matched_data.append({
                    'image_path': None,  # Mark as no image
                    'report': report_info['full_report'],
                    'findings': report_info['findings'],
                    'impression': report_info['impression'],
                    'report_id': report_id
                })
    
    # Filter out data without images
    matched_data = [item for item in matched_data if item['image_path'] is not None]
    
    print(f"\nSuccessfully matched {len(matched_data)} image-report pairs")
    
    # Check if image files exist
    print("\nVerifying image files...")
    valid_data = []
    for item in tqdm(matched_data, desc="Verifying images"):
        img_path = image_dir / item['image_path'].replace('images/', '')
        if img_path.exists():
            valid_data.append(item)
        else:
            print(f"Warning: Image file does not exist: {img_path}")
    
    print(f"Valid data: {len(valid_data)} entries")
    
    # Randomly shuffle data
    random.shuffle(valid_data)
    
    # Split dataset
    total = len(valid_data)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    
    train_data = valid_data[:train_size]
    val_data = valid_data[train_size:train_size + val_size]
    test_data = valid_data[train_size + val_size:]
    
    print(f"\nDataset split:")
    print(f"  Training set: {len(train_data)} entries ({len(train_data)/total*100:.1f}%)")
    print(f"  Validation set: {len(val_data)} entries ({len(val_data)/total*100:.1f}%)")
    print(f"  Test set: {len(test_data)} entries ({len(test_data)/total*100:.1f}%)")
    
    # Save JSON files (keep only necessary fields)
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
    
    # Save files
    train_file = output_dir / 'train.json'
    val_file = output_dir / 'val.json'
    test_file = output_dir / 'test.json'
    
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(train_json, f, ensure_ascii=False, indent=2)
    print(f"\nTraining set saved: {train_file}")
    
    with open(val_file, 'w', encoding='utf-8') as f:
        json.dump(val_json, f, ensure_ascii=False, indent=2)
    print(f"Validation set saved: {val_file}")
    
    with open(test_file, 'w', encoding='utf-8') as f:
        json.dump(test_json, f, ensure_ascii=False, indent=2)
    print(f"Test set saved: {test_file}")
    
    # Copy image files to output directory (optional, can comment out if not needed)
    print("\nCopying image files to output directory...")
    print("(You can skip this step if images are already in the correct location)")
    
    # Show some examples
    print("\nSample data:")
    if train_json:
        print(f"\nTraining set example:")
        print(f"  Image: {train_json[0]['image_path']}")
        print(f"  Report: {train_json[0]['report'][:100]}...")
    
    print("\n" + "=" * 60)
    print("Data processing complete!")
    print("=" * 60)
    print(f"\nNext steps:")
    print(f"1. Ensure image files are in: {images_output_dir}")
    print(f"2. Or modify image_path in JSON to point to actual image location")
    print(f"3. Start training: python train.py --image_dir {images_output_dir} --train_file {train_file} --val_file {val_file}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Process IU X-Ray Dataset')
    parser.add_argument('--image_dir', type=str, 
                       default='/home/wangzai/下载/Final/NLMCXR_png',
                       help='PNG image directory')
    parser.add_argument('--report_dir', type=str,
                       default='/home/wangzai/下载/Final/NLMCXR_reports/ecgen-radiology',
                       help='XML report directory')
    parser.add_argument('--output_dir', type=str,
                       default='./data',
                       help='Output directory')
    parser.add_argument('--train_ratio', type=float, default=0.7,
                       help='Training set ratio')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                       help='Validation set ratio')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    
    # Process dataset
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
