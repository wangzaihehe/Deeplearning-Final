"""
Test Script - Verify model can be created and run correctly
"""
import torch
import torch.nn as nn
from models.model import ImageToTextModel


def test_model_creation():
    """Test model creation"""
    print("=" * 50)
    print("Testing Model Creation and Basic Functions")
    print("=" * 50)
    
    # Parameters
    vocab_size = 1000
    batch_size = 2
    embed_dim = 512
    
    print(f"\n1. Creating model...")
    print(f"   Vocabulary size: {vocab_size}")
    print(f"   Embedding dimension: {embed_dim}")
    
    model = ImageToTextModel(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        num_heads=8,
        num_layers=3,  # Use fewer layers for testing
        max_seq_length=50
    )
    
    # Calculate parameter count
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print("   ✓ Model created successfully")
    
    # Test forward pass
    print(f"\n2. Testing forward pass...")
    # Device (prefer MPS, then CUDA, finally CPU)
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    model = model.to(device)
    model.eval()
    
    # Create dummy input
    images = torch.randn(batch_size, 3, 224, 224).to(device)
    captions = torch.randint(0, vocab_size, (batch_size, 20)).to(device)
    
    print(f"   Input image shape: {images.shape}")
    print(f"   Input text shape: {captions.shape}")
    
    # Training mode forward pass
    with torch.no_grad():
        output = model(images, captions)
        print(f"   Output shape: {output.shape}")
        print("   ✓ Training mode forward pass successful")
    
    # Inference mode (generation)
    print(f"\n3. Testing text generation...")
    with torch.no_grad():
        generated = model.generate(images, max_length=30)
        print(f"   Generated sequence shape: {generated.shape}")
        print(f"   Generated sequence example: {generated[0][:10].cpu().numpy()}")
        print("   ✓ Text generation successful")
    
    # Test loss calculation
    print(f"\n4. Testing loss calculation...")
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    loss = criterion(output.reshape(-1, vocab_size), captions[:, 1:].transpose(0, 1).reshape(-1))
    print(f"   Loss value: {loss.item():.4f}")
    print("   ✓ Loss calculation successful")
    
    print("\n" + "=" * 50)
    print("All tests passed! Model is ready to use.")
    print("=" * 50)


def test_data_loader():
    """Test data loader"""
    print("\n" + "=" * 50)
    print("Testing Data Loader")
    print("=" * 50)
    
    try:
        from utils.data_loader import MedicalImageDataset
        import json
        import os
        
        # Create sample data
        test_data = [
            {
                "image_path": "test1.png",
                "report": "Frontal chest X-ray showing cardiomegaly."
            },
            {
                "image_path": "test2.png",
                "report": "Normal chest X-ray."
            }
        ]
        
        # Save temporary JSON file
        test_json = "test_data.json"
        with open(test_json, 'w', encoding='utf-8') as f:
            json.dump(test_data, f, ensure_ascii=False, indent=2)
        
        # Create dataset (even if images don't exist)
        dataset = MedicalImageDataset(
            image_dir="./data/images",
            report_file=test_json,
            vocab=None,
            max_length=50,
            transform=None,
            split='test'
        )
        
        print(f"   Dataset size: {len(dataset)}")
        print(f"   Vocabulary size: {dataset.vocab_size}")
        print("   ✓ Data loader created successfully")
        
        # Cleanup
        if os.path.exists(test_json):
            os.remove(test_json)
        
    except Exception as e:
        print(f"   ⚠ Data loader test failed: {e}")
        print("   Note: This may be normal as it requires actual data files")


def test_metrics():
    """Test evaluation metrics"""
    print("\n" + "=" * 50)
    print("Testing Evaluation Metrics")
    print("=" * 50)
    
    try:
        from utils.metrics import calculate_bleu, calculate_rouge_l
        
        reference = "Frontal chest X-ray showing cardiomegaly with pulmonary edema."
        candidate = "Chest X-ray shows cardiomegaly and pulmonary edema."
        
        bleu = calculate_bleu(reference, candidate)
        rouge = calculate_rouge_l(reference, candidate)
        
        print(f"   Reference text: {reference}")
        print(f"   Candidate text: {candidate}")
        print(f"   BLEU score: {bleu:.4f}")
        print(f"   ROUGE-L score: {rouge:.4f}")
        print("   ✓ Evaluation metrics calculation successful")
        
    except Exception as e:
        print(f"   ⚠ Evaluation metrics test failed: {e}")


def main():
    """Run all tests"""
    print("\nStarting tests...\n")
    
    # Test model
    test_model_creation()
    
    # Test data loader
    test_data_loader()
    
    # Test evaluation metrics
    test_metrics()
    
    print("\n" + "=" * 50)
    print("Tests complete!")
    print("=" * 50)
    print("\nIf all tests passed, you can start preparing data and training the model.")
    print("Please refer to QUICKSTART.md for detailed usage instructions.\n")


if __name__ == '__main__':
    main()
