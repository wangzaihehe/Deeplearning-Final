# Medical Image Report Generation

A deep learning-based medical image to text report generation system using CNN encoder and Transformer decoder architecture to generate diagnostic reports from chest X-ray images.

## Table of Contents

- [Overview](#overview)
- [Requirements](#requirements)
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Usage](#usage)
  - [Training](#training)
  - [Evaluation](#evaluation)
  - [Visualization](#visualization)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)

## Overview

This project implements an end-to-end neural network model that automatically generates radiology reports from chest X-ray images. The model consists of:

- **Encoder**: Pretrained ResNet-50 for extracting visual features from X-ray images
- **Decoder**: Transformer-based decoder for generating text reports

The model is trained on the IU X-Ray dataset (Indiana University Chest X-Ray Collection) containing 7,470 image-report pairs.

## Requirements

- Python 3.7+
- PyTorch 1.9.0+
- CUDA-capable GPU (recommended) or CPU
- 8GB+ RAM

## Installation

### 1. Clone or Download the Repository

```bash
cd Deeplearning-Final
```

### 2. Create Virtual Environment (Recommended)

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torchvision; print(f'Torchvision: {torchvision.__version__}')"
```

## Dataset Preparation

### Download IU X-Ray Dataset

1. Visit https://openi.nlm.nih.gov/faq
2. Find "Chest X-ray images in Open-i (Indiana University Chest X-ray Collect)"
3. Download:
   - **PNG images** - All chest X-ray images (PNG format)
   - **Reports** - XML report files

### Organize Data Structure

Extract the downloaded files and organize them as follows:

```
your_data_directory/
├── NLMCXR_png/              # PNG images directory
│   ├── CXR1_IM-0001-1001.png
│   ├── CXR1_IM-0001-1002.png
│   └── ...
└── NLMCXR_reports/          # Reports directory
    └── ecgen-radiology/
        ├── 1.xml
        ├── 2.xml
        └── ...
```

### Process Dataset

Run the data processing script to convert images and XML reports into JSON format:

```bash
python process_iu_xray_data.py \
    --image_dir /path/to/NLMCXR_png \
    --report_dir /path/to/NLMCXR_reports/ecgen-radiology \
    --output_dir ./data \
    --train_ratio 0.7 \
    --val_ratio 0.15
```

This will generate:
- `data/train.json` - Training set (70%)
- `data/val.json` - Validation set (15%)
- `data/test.json` - Test set (15%)

**Note**: The default paths in the script are configured for the project. Update them if your data is in a different location.

## Usage

### Training

#### Basic Training

```bash
python train.py \
    --image_dir /path/to/NLMCXR_png \
    --train_file ./data/train.json \
    --val_file ./data/val.json \
    --batch_size 16 \
    --epochs 50 \
    --lr 1e-4 \
    --save_dir ./checkpoints
```

#### Advanced Training Options

```bash
python train.py \
    --image_dir /path/to/NLMCXR_png \
    --train_file ./data/train.json \
    --val_file ./data/val.json \
    --test_file ./data/test.json \
    --batch_size 16 \
    --epochs 50 \
    --lr 1e-4 \
    --embed_dim 512 \
    --num_heads 8 \
    --num_layers 6 \
    --max_length 200 \
    --save_dir ./checkpoints \
    --encoder_trainable  # Fine-tune encoder (optional, requires more resources)
```

#### Resume Training

```bash
python train.py \
    --resume ./checkpoints/checkpoint_epoch_20.pth \
    --image_dir /path/to/NLMCXR_png \
    --train_file ./data/train.json \
    --val_file ./data/val.json
```

**Training Parameters:**

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--image_dir` | Image directory path | `./data/images` |
| `--train_file` | Training set JSON file | `./data/train.json` |
| `--val_file` | Validation set JSON file | `./data/val.json` |
| `--batch_size` | Batch size | `16` |
| `--epochs` | Number of epochs | `50` |
| `--lr` | Learning rate | `1e-4` |
| `--embed_dim` | Embedding dimension | `512` |
| `--num_heads` | Number of attention heads | `8` |
| `--num_layers` | Number of Transformer layers | `6` |
| `--max_length` | Maximum sequence length | `200` |
| `--save_dir` | Model save directory | `./checkpoints` |
| `--encoder_trainable` | Fine-tune ResNet encoder | `False` |
| `--resume` | Resume from checkpoint | `None` |

### Evaluation

#### Evaluate Test Set

```bash
python evaluate.py \
    --checkpoint ./checkpoints/checkpoint_epoch_50.pth \
    --test_file ./data/test.json \
    --image_dir /path/to/NLMCXR_png \
    --save_results \
    --output_dir ./results
```

#### Single Image Prediction

```bash
python evaluate.py \
    --checkpoint ./checkpoints/checkpoint_epoch_50.pth \
    --single_image /path/to/image.png
```

**Evaluation Parameters:**

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--checkpoint` | Model checkpoint path | **Required** |
| `--test_file` | Test set JSON file | `./data/test.json` |
| `--image_dir` | Image directory path | `./data/images` |
| `--batch_size` | Batch size | `16` |
| `--save_results` | Save evaluation results | `False` |
| `--output_dir` | Results output directory | `./results` |
| `--single_image` | Single image path | `None` |

### Visualization

Generate training history and evaluation result plots:

```bash
python visualize.py \
    --history_file ./checkpoints/training_history.json \
    --results_file ./results/evaluation_results.json \
    --output_dir ./plots
```

This creates:
- `plots/training_history.png` - Training and validation loss/score curves
- `plots/evaluation_results.png` - BLEU and ROUGE-L score distributions

## Model Architecture

### Encoder (Image Encoder)

- **Backbone**: Pretrained ResNet-50 (ImageNet)
- **Output**: 512-dimensional feature vector
- **Configurable**: Can freeze or fine-tune ResNet parameters

### Decoder (Text Decoder)

- **Architecture**: Transformer decoder
- **Layers**: 6 decoder layers
- **Attention Heads**: 8
- **Feed-forward Dimension**: 2048
- **Max Sequence Length**: 200 tokens

### Generation Strategy

- **Temperature Sampling**: T=0.7 for diverse outputs
- **Top-k Filtering**: k=40 to limit vocabulary
- **Repetition Penalty**: 1.5 to reduce repetitive words

### Training Strategy

- **Loss Function**: Cross-entropy with padding mask
- **Optimizer**: Adam (lr=1e-4)
- **Scheduler**: ReduceLROnPlateau (patience=3, factor=0.5)
- **Gradient Clipping**: max_norm=1.0
- **Teacher Forcing**: Used during training

## Results

### Dataset Statistics

- **Total Samples**: 7,470 image-report pairs
- **Training Set**: 5,229 (70%)
- **Validation Set**: 1,120 (15%)
- **Test Set**: 1,121 (15%)
- **Vocabulary Size**: 1,649 words

### Training Performance

After 50 epochs:
- **Train Loss**: 5.22 → 4.61 (↓11.7%)
- **Validation Loss**: 5.07 → 4.48 (↓11.6%)

### Evaluation Metrics (Test Set)

- **Average BLEU**: 0.89%
- **Average ROUGE-L**: 19.9%
- **Max BLEU**: 5.4%
- **Max ROUGE-L**: 41.4%

**Note**: Low BLEU scores are expected due to the complexity of medical report generation and the diversity of valid report phrasings. ROUGE-L scores indicate the model captures relevant medical terminology.

### Sample Output

**Reference**: "No acute cardiopulmonary disease"

**Generated**: "heart size normal lungs clear no effusion pneumothorax"

The model successfully learns medical vocabulary (cardiomediastinal, pleural, pneumothorax, etc.) and generates coherent medical descriptions.

## Project Structure

```
.
├── models/                      # Model definitions
│   ├── __init__.py
│   ├── encoder.py              # CNN image encoder (ResNet-50)
│   ├── decoder.py              # Transformer text decoder
│   └── model.py                # Complete model (encoder + decoder)
├── utils/                       # Utility functions
│   ├── __init__.py
│   ├── data_loader.py          # Data loading and preprocessing
│   └── metrics.py              # Evaluation metrics (BLEU, ROUGE-L)
├── data/                        # Data directory (created after processing)
│   ├── train.json              # Training set
│   ├── val.json                # Validation set
│   └── test.json               # Test set
├── checkpoints/                 # Model checkpoints (created during training)
│   ├── best_model.pth          # Best model (if exists)
│   ├── checkpoint_epoch_*.pth  # Periodic checkpoints
│   ├── vocab.json              # Vocabulary
│   └── training_history.json   # Training history
├── results/                     # Evaluation results (created during evaluation)
│   └── evaluation_results.json
├── plots/                       # Visualization plots
│   ├── training_history.png
│   └── evaluation_results.png
├── train.py                     # Training script
├── evaluate.py                  # Evaluation script
├── visualize.py                 # Visualization script
├── process_iu_xray_data.py     # Data processing script
├── test_model.py                # Model testing script
├── prepare_data.py              # Data preparation helper
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Troubleshooting

### GPU Memory Issues

If you encounter out-of-memory errors:

```bash
# Reduce batch size
python train.py --batch_size 8 ...

# Reduce model size
python train.py --embed_dim 256 --num_layers 4 ...
```

### Slow Training

- Ensure CUDA is available: `python -c "import torch; print(torch.cuda.is_available())"`
- Use GPU: Training is significantly faster on GPU
- Reduce batch size if needed

### Low Performance

This is expected for this challenging task. The model demonstrates:
- Learning of medical terminology
- Coherent word generation
- Room for improvement with:
  - More training data
  - Fine-tuning the encoder
  - Longer training
  - Beam search decoding

### MPS (Apple Silicon) Support

The code automatically detects and uses MPS (Metal Performance Shaders) on Apple Silicon Macs. No additional configuration needed.

### Data Path Issues

If images are not found, check:
1. Image paths in JSON files are correct
2. `--image_dir` points to the correct directory
3. Image files actually exist

## Citation

If you use this code or reference this work, please cite:

```
Medical Image Report Generation Using Deep Learning
Deep Learning Final Project
Indiana University Chest X-Ray Dataset
```

## License

This project is for academic research purposes only.

## References

- Indiana University Chest X-ray Collect: https://openi.nlm.nih.gov/
- Transformer: "Attention Is All You Need" (Vaswani et al., 2017)
- ResNet: "Deep Residual Learning for Image Recognition" (He et al., 2016)

## Acknowledgments

- IU X-Ray dataset provided by National Library of Medicine
- PyTorch and torchvision communities
