"""
Unit tests for TextDecoder module
"""
import torch
import pytest
import math
from models.decoder import TextDecoder, PositionalEncoding


class TestPositionalEncoding:
    """Test suite for PositionalEncoding"""
    
    def test_positional_encoding_initialization(self):
        """Test positional encoding initialization"""
        d_model = 512
        max_len = 5000
        pos_encoder = PositionalEncoding(d_model, max_len)
        
        assert pos_encoder.pe.shape == (max_len, 1, d_model)
    
    def test_positional_encoding_forward(self):
        """Test positional encoding forward pass"""
        d_model = 128
        seq_len = 10
        batch_size = 4
        pos_encoder = PositionalEncoding(d_model, max_len=100)
        
        x = torch.randn(seq_len, batch_size, d_model)
        output = pos_encoder(x)
        
        assert output.shape == (seq_len, batch_size, d_model)
        # Output should be different from input (positional encoding added)
        assert not torch.allclose(output, x)
    
    def test_positional_encoding_values(self):
        """Test that positional encoding values are reasonable"""
        d_model = 64
        pos_encoder = PositionalEncoding(d_model, max_len=100)
        
        # Check that values are in reasonable range (sin/cos are in [-1, 1])
        assert pos_encoder.pe.abs().max() <= 1.0


class TestTextDecoder:
    """Test suite for TextDecoder"""
    
    def test_decoder_initialization(self):
        """Test decoder initialization"""
        vocab_size = 1000
        embed_dim = 512
        decoder = TextDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=8,
            num_layers=6
        )
        
        assert decoder.vocab_size == vocab_size
        assert decoder.embed_dim == embed_dim
        assert decoder.embedding.num_embeddings == vocab_size
        assert decoder.embedding.embedding_dim == embed_dim
        assert decoder.fc_out.out_features == vocab_size
        assert decoder.fc_out.in_features == embed_dim
    
    def test_decoder_forward_pass_2d_memory(self):
        """Test decoder forward pass with 2D memory (batch_size, embed_dim)"""
        vocab_size = 100
        embed_dim = 128
        batch_size = 4
        seq_len = 10
        
        decoder = TextDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=4,
            num_layers=2
        )
        decoder.eval()
        
        tgt = torch.randint(0, vocab_size, (seq_len, batch_size))
        memory = torch.randn(batch_size, embed_dim)  # 2D memory
        
        with torch.no_grad():
            output = decoder(tgt, memory)
        
        assert output.shape == (seq_len, batch_size, vocab_size)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    def test_decoder_forward_pass_3d_memory(self):
        """Test decoder forward pass with 3D memory (seq_len, batch_size, embed_dim)"""
        vocab_size = 100
        embed_dim = 128
        batch_size = 4
        seq_len = 10
        memory_len = 5
        
        decoder = TextDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=4,
            num_layers=2
        )
        decoder.eval()
        
        tgt = torch.randint(0, vocab_size, (seq_len, batch_size))
        memory = torch.randn(memory_len, batch_size, embed_dim)  # 3D memory
        
        with torch.no_grad():
            output = decoder(tgt, memory)
        
        assert output.shape == (seq_len, batch_size, vocab_size)
    
    def test_decoder_forward_pass_with_mask(self):
        """Test decoder forward pass with target mask"""
        vocab_size = 100
        embed_dim = 128
        batch_size = 2
        seq_len = 5
        
        decoder = TextDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=4,
            num_layers=2
        )
        decoder.eval()
        
        tgt = torch.randint(0, vocab_size, (seq_len, batch_size))
        memory = torch.randn(batch_size, embed_dim)
        
        # Create causal mask
        tgt_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
        tgt_mask = tgt_mask.masked_fill(tgt_mask == 1, float('-inf'))
        
        with torch.no_grad():
            output = decoder(tgt, memory, tgt_mask=tgt_mask)
        
        assert output.shape == (seq_len, batch_size, vocab_size)
    
    def test_decoder_forward_pass_with_padding_mask(self):
        """Test decoder forward pass with padding mask"""
        vocab_size = 100
        embed_dim = 128
        batch_size = 2
        seq_len = 5
        
        decoder = TextDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=4,
            num_layers=2
        )
        decoder.eval()
        
        tgt = torch.randint(0, vocab_size, (seq_len, batch_size))
        memory = torch.randn(batch_size, embed_dim)
        
        # Create padding mask (first sequence has padding at end)
        tgt_key_padding_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
        tgt_key_padding_mask[0, 3:] = True  # First sequence padded from position 3
        
        with torch.no_grad():
            output = decoder(tgt, memory, tgt_key_padding_mask=tgt_key_padding_mask)
        
        assert output.shape == (seq_len, batch_size, vocab_size)
    
    def test_decoder_invalid_memory_dimension(self):
        """Test decoder raises error for invalid memory dimensions"""
        vocab_size = 100
        embed_dim = 128
        batch_size = 2
        seq_len = 5
        
        decoder = TextDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=4,
            num_layers=2
        )
        
        tgt = torch.randint(0, vocab_size, (seq_len, batch_size))
        memory = torch.randn(batch_size, embed_dim, 10, 10)  # Invalid 4D memory
        
        with pytest.raises(ValueError, match="memory must be 2D or 3D"):
            decoder(tgt, memory)
    
    def test_decoder_memory_batch_size_mismatch(self):
        """Test decoder raises error for batch size mismatch"""
        vocab_size = 100
        embed_dim = 128
        batch_size_tgt = 2
        batch_size_memory = 3
        seq_len = 5
        
        decoder = TextDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=4,
            num_layers=2
        )
        
        tgt = torch.randint(0, vocab_size, (seq_len, batch_size_tgt))
        memory = torch.randn(batch_size_memory, embed_dim)
        
        with pytest.raises(AssertionError):
            decoder(tgt, memory)
    
    def test_decoder_different_vocab_sizes(self):
        """Test decoder with different vocabulary sizes"""
        for vocab_size in [100, 500, 1000, 5000]:
            decoder = TextDecoder(
                vocab_size=vocab_size,
                embed_dim=128,
                num_heads=4,
                num_layers=2
            )
            assert decoder.embedding.num_embeddings == vocab_size
            assert decoder.fc_out.out_features == vocab_size
    
    def test_decoder_different_embed_dims(self):
        """Test decoder with different embedding dimensions"""
        for embed_dim in [128, 256, 512, 1024]:
            decoder = TextDecoder(
                vocab_size=1000,
                embed_dim=embed_dim,
                num_heads=8,
                num_layers=2
            )
            assert decoder.embed_dim == embed_dim
            assert decoder.embedding.embedding_dim == embed_dim
    
    def test_decoder_different_num_layers(self):
        """Test decoder with different numbers of layers"""
        for num_layers in [1, 2, 4, 6, 12]:
            decoder = TextDecoder(
                vocab_size=1000,
                embed_dim=512,
                num_heads=8,
                num_layers=num_layers
            )
            assert len(decoder.transformer_decoder.layers) == num_layers
