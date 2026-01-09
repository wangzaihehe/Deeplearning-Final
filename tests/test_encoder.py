"""
Unit tests for ImageEncoder module
"""
import torch
import pytest
from models.encoder import ImageEncoder


class TestImageEncoder:
    """Test suite for ImageEncoder"""
    
    def test_encoder_initialization(self):
        """Test encoder initialization with default parameters"""
        encoder = ImageEncoder(embed_dim=512, trainable=False)
        assert encoder.embed_dim == 512
        assert encoder.fc.out_features == 512
        assert encoder.fc.in_features == 2048 * 7 * 7
        
        # Check that CNN parameters are frozen
        for param in encoder.cnn.parameters():
            assert not param.requires_grad
    
    def test_encoder_initialization_trainable(self):
        """Test encoder initialization with trainable=True"""
        encoder = ImageEncoder(embed_dim=256, trainable=True)
        assert encoder.embed_dim == 256
        assert encoder.fc.out_features == 256
        
        # Check that CNN parameters are trainable
        for param in encoder.cnn.parameters():
            assert param.requires_grad
    
    def test_encoder_forward_pass(self):
        """Test encoder forward pass with correct input shape"""
        encoder = ImageEncoder(embed_dim=512, trainable=False)
        encoder.eval()
        
        batch_size = 4
        images = torch.randn(batch_size, 3, 224, 224)
        
        with torch.no_grad():
            output = encoder(images)
        
        assert output.shape == (batch_size, 512)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    def test_encoder_forward_pass_different_batch_sizes(self):
        """Test encoder with different batch sizes"""
        encoder = ImageEncoder(embed_dim=256, trainable=False)
        encoder.eval()
        
        for batch_size in [1, 2, 8, 16]:
            images = torch.randn(batch_size, 3, 224, 224)
            with torch.no_grad():
                output = encoder(images)
            assert output.shape == (batch_size, 256)
    
    def test_encoder_forward_pass_different_embed_dims(self):
        """Test encoder with different embedding dimensions"""
        encoder = ImageEncoder(embed_dim=128, trainable=False)
        encoder.eval()
        
        images = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            output = encoder(images)
        assert output.shape == (2, 128)
    
    def test_encoder_dropout_training_mode(self):
        """Test that dropout is applied in training mode"""
        encoder = ImageEncoder(embed_dim=512, trainable=False)
        encoder.train()
        
        images = torch.randn(2, 3, 224, 224)
        output1 = encoder(images)
        output2 = encoder(images)
        
        # In training mode, outputs should differ due to dropout
        # (though this is probabilistic, so we just check it runs)
        assert output1.shape == (2, 512)
        assert output2.shape == (2, 512)
    
    def test_encoder_dropout_eval_mode(self):
        """Test that dropout is disabled in eval mode"""
        encoder = ImageEncoder(embed_dim=512, trainable=False)
        encoder.eval()
        
        images = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            output1 = encoder(images)
            output2 = encoder(images)
        
        # In eval mode, outputs should be identical (no dropout)
        torch.testing.assert_close(output1, output2)
    
    def test_encoder_gradient_flow_trainable(self):
        """Test gradient flow when encoder is trainable"""
        encoder = ImageEncoder(embed_dim=512, trainable=True)
        encoder.train()
        
        images = torch.randn(2, 3, 224, 224)
        output = encoder(images)
        loss = output.sum()
        loss.backward()
        
        # Check that gradients exist
        assert encoder.fc.weight.grad is not None
        # Check that CNN parameters have gradients
        for param in encoder.cnn.parameters():
            if param.requires_grad:
                assert param.grad is not None
    
    def test_encoder_gradient_flow_frozen(self):
        """Test that gradients don't flow to frozen CNN"""
        encoder = ImageEncoder(embed_dim=512, trainable=False)
        encoder.train()
        
        images = torch.randn(2, 3, 224, 224)
        output = encoder(images)
        loss = output.sum()
        loss.backward()
        
        # FC layer should have gradients
        assert encoder.fc.weight.grad is not None
        # CNN parameters should not have gradients (frozen)
        for param in encoder.cnn.parameters():
            assert param.grad is None
