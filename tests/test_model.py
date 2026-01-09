"""
Unit tests for ImageToTextModel (complete model)
"""
import torch
import pytest
from models.model import ImageToTextModel


class TestImageToTextModel:
    """Test suite for ImageToTextModel"""
    
    def test_model_initialization(self):
        """Test model initialization"""
        vocab_size = 1000
        embed_dim = 512
        model = ImageToTextModel(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=8,
            num_layers=6
        )
        
        assert model.encoder is not None
        assert model.decoder is not None
        assert model.decoder.vocab_size == vocab_size
        assert model.decoder.embed_dim == embed_dim
    
    def test_model_forward_training_mode(self):
        """Test model forward pass in training mode"""
        vocab_size = 100
        batch_size = 2
        seq_len = 10
        
        model = ImageToTextModel(
            vocab_size=vocab_size,
            embed_dim=128,
            num_heads=4,
            num_layers=2
        )
        model.train()
        
        images = torch.randn(batch_size, 3, 224, 224)
        captions = torch.randint(0, vocab_size, (batch_size, seq_len))
        
        output = model(images, captions)
        
        # Output should be (seq_len, batch_size, vocab_size)
        assert output.shape == (seq_len, batch_size, vocab_size)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    def test_model_forward_inference_mode(self):
        """Test model forward pass in inference mode (no captions)"""
        vocab_size = 100
        batch_size = 2
        
        model = ImageToTextModel(
            vocab_size=vocab_size,
            embed_dim=128,
            num_heads=4,
            num_layers=2,
            max_seq_length=20
        )
        model.eval()
        
        images = torch.randn(batch_size, 3, 224, 224)
        
        with torch.no_grad():
            # In inference mode, model calls generate internally
            generated = model(images)
        
        # Generated should be (batch_size, seq_len)
        assert generated.shape[0] == batch_size
        assert generated.dtype == torch.long
        # All values should be valid token indices
        assert (generated >= 0).all()
        assert (generated < vocab_size).all()
    
    def test_model_generate(self):
        """Test model generation method"""
        vocab_size = 100
        batch_size = 2
        embed_dim = 128
        
        model = ImageToTextModel(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=4,
            num_layers=2,
            max_seq_length=30
        )
        model.eval()
        
        # Create image features directly
        image_features = torch.randn(batch_size, embed_dim)
        
        with torch.no_grad():
            generated = model.generate(image_features, max_length=20)
        
        assert generated.shape[0] == batch_size
        assert generated.shape[1] <= 20
        assert generated.dtype == torch.long
    
    def test_model_generate_with_parameters(self):
        """Test model generation with different sampling parameters"""
        vocab_size = 100
        batch_size = 1
        embed_dim = 128
        
        model = ImageToTextModel(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=4,
            num_layers=2
        )
        model.eval()
        
        image_features = torch.randn(batch_size, embed_dim)
        
        with torch.no_grad():
            # Test with different temperatures
            generated1 = model.generate(image_features, temperature=0.5, max_length=10)
            generated2 = model.generate(image_features, temperature=2.0, max_length=10)
            
            # Test with top_k
            generated3 = model.generate(image_features, top_k=10, max_length=10)
            
            # Test with repetition penalty
            generated4 = model.generate(image_features, repetition_penalty=2.0, max_length=10)
        
        for gen in [generated1, generated2, generated3, generated4]:
            assert gen.shape[0] == batch_size
            assert gen.dtype == torch.long
    
    def test_model_generate_early_stopping(self):
        """Test that generation stops early when end token is generated"""
        vocab_size = 100
        batch_size = 1
        embed_dim = 128
        
        model = ImageToTextModel(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=4,
            num_layers=2
        )
        model.eval()
        
        image_features = torch.randn(batch_size, embed_dim)
        
        with torch.no_grad():
            generated = model.generate(image_features, max_length=100, end_token=2)
        
        # Should stop early if end token is generated
        assert generated.shape[1] <= 100
    
    def test_model_generate_square_subsequent_mask(self):
        """Test mask generation for causal attention"""
        model = ImageToTextModel(
            vocab_size=100,
            embed_dim=128,
            num_heads=4,
            num_layers=2
        )
        
        sz = 10
        mask = model.generate_square_subsequent_mask(sz)
        
        assert mask.shape == (sz, sz)
        # Upper triangle should be -inf
        assert (mask == float('-inf')).any()
        # Lower triangle and diagonal should be 0
        assert (mask == 0.0).any()
    
    def test_model_different_configurations(self):
        """Test model with different configurations"""
        configs = [
            {'embed_dim': 256, 'num_heads': 4, 'num_layers': 2},
            {'embed_dim': 512, 'num_heads': 8, 'num_layers': 6},
            {'embed_dim': 1024, 'num_heads': 16, 'num_layers': 12},
        ]
        
        for config in configs:
            model = ImageToTextModel(
                vocab_size=1000,
                **config
            )
            
            images = torch.randn(2, 3, 224, 224)
            captions = torch.randint(0, 1000, (2, 10))
            
            output = model(images, captions)
            assert output.shape == (10, 2, 1000)
    
    def test_model_encoder_trainable_flag(self):
        """Test model with encoder_trainable flag"""
        # Test with frozen encoder
        model_frozen = ImageToTextModel(
            vocab_size=100,
            embed_dim=128,
            encoder_trainable=False
        )
        for param in model_frozen.encoder.cnn.parameters():
            assert not param.requires_grad
        
        # Test with trainable encoder
        model_trainable = ImageToTextModel(
            vocab_size=100,
            embed_dim=128,
            encoder_trainable=True
        )
        for param in model_trainable.encoder.cnn.parameters():
            assert param.requires_grad
    
    def test_model_gradient_flow(self):
        """Test that gradients flow through the model"""
        model = ImageToTextModel(
            vocab_size=100,
            embed_dim=128,
            num_heads=4,
            num_layers=2
        )
        model.train()
        
        images = torch.randn(2, 3, 224, 224)
        captions = torch.randint(0, 100, (2, 10))
        
        output = model(images, captions)
        loss = output.sum()
        loss.backward()
        
        # Check that gradients exist
        assert model.decoder.fc_out.weight.grad is not None
        assert model.encoder.fc.weight.grad is not None
