"""
Data Preparation Script
Helps convert IU X-Ray dataset to JSON format required by the project

Note: This script is an example, you need to adjust according to actual dataset format
"""
import os
import json
import argparse
from pathlib import Path


def prepare_iu_xray_data(data_dir, output_dir, train_ratio=0.7, val_ratio=0.15):
    """
    Prepare IU X-Ray dataset
    
    Note: This is an example function, you need to modify according to actual dataset format
    
    Args:
        data_dir: Raw data directory
        output_dir: Output directory
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # This needs to be modified according to actual dataset format
    # Example: Assuming data is in data_dir directory, containing images and report files
    
    print("=" * 50)
    print("Data Preparation Script")
    print("=" * 50)
    print("\nThis script needs to be modified according to your actual dataset format.")
    print("\nPlease follow these steps:")
    print("1. Download IU X-Ray dataset from https://openi.nlm.nih.gov/")
    print("2. Understand the directory structure and file format of the dataset")
    print("3. Modify this script to match your data format")
    print("4. Run the script to generate train.json, val.json, test.json")
    print("\nExpected JSON format:")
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
    
    # Example code framework (needs to be modified according to actual situation)
    data_list = []
    
    # TODO: Read actual data files
    # For example:
    # - If data is XML format, use xml.etree.ElementTree to parse
    # - If data is CSV format, use pandas to read
    # - If data is other format, adjust accordingly
    
    # Example: Traverse image directory
    image_dir = os.path.join(data_dir, 'images')
    if os.path.exists(image_dir):
        image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"\nFound {len(image_files)} images")
        
        # TODO: Match corresponding report text
        # This needs to be matched according to actual data format
    
    # Split dataset
    total = len(data_list)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    
    train_data = data_list[:train_size]
    val_data = data_list[train_size:train_size + val_size]
    test_data = data_list[train_size + val_size:]
    
    # Save JSON files
    train_file = os.path.join(output_dir, 'train.json')
    val_file = os.path.join(output_dir, 'val.json')
    test_file = os.path.join(output_dir, 'test.json')
    
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    print(f"Training set saved: {train_file} ({len(train_data)} entries)")
    
    with open(val_file, 'w', encoding='utf-8') as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)
    print(f"Validation set saved: {val_file} ({len(val_data)} entries)")
    
    with open(test_file, 'w', encoding='utf-8') as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)
    print(f"Test set saved: {test_file} ({len(test_data)} entries)")
    
    print("\nData preparation complete!")


def create_sample_data(output_dir):
    """Create sample data for testing"""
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
    
    # Save as train, val, test sets (for testing only)
    train_file = os.path.join(output_dir, 'train.json')
    val_file = os.path.join(output_dir, 'val.json')
    test_file = os.path.join(output_dir, 'test.json')
    
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(sample_data, f, ensure_ascii=False, indent=2)
    
    with open(val_file, 'w', encoding='utf-8') as f:
        json.dump(sample_data[:1], f, ensure_ascii=False, indent=2)
    
    with open(test_file, 'w', encoding='utf-8') as f:
        json.dump(sample_data[:1], f, ensure_ascii=False, indent=2)
    
    print(f"Sample data created in: {output_dir}")
    print("Note: This is just sample data, replace with real data for actual use")


def main():
    parser = argparse.ArgumentParser(description='Prepare IU X-Ray Dataset')
    parser.add_argument('--data_dir', type=str, default='./raw_data', 
                       help='Raw data directory')
    parser.add_argument('--output_dir', type=str, default='./data',
                       help='Output directory')
    parser.add_argument('--train_ratio', type=float, default=0.7,
                       help='Training set ratio')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                       help='Validation set ratio')
    parser.add_argument('--create_sample', action='store_true',
                       help='Create sample data for testing')
    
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
