"""
Transformer Decoder Module - For generating text reports
"""
import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """Positional Encoding"""
    
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: (seq_len, batch_size, d_model)
        """
        x = x + self.pe[:x.size(0), :]
        return x


class TextDecoder(nn.Module):
    """Transformer-based Text Decoder"""
    
    def __init__(self, vocab_size, embed_dim=512, num_heads=8, num_layers=6, 
                 dim_feedforward=2048, max_seq_length=200, dropout=0.1):
        """
        Args:
            vocab_size: Vocabulary size
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            num_layers: Number of Transformer layers
            dim_feedforward: Feed-forward network dimension
            max_seq_length: Maximum sequence length
            dropout: Dropout rate
        """
        super(TextDecoder, self).__init__()
        
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size
        
        # Word embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(embed_dim, max_seq_length)
        
        # Transformer decoder layer
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Output layer
        self.fc_out = nn.Linear(embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, tgt, memory, tgt_mask=None, tgt_key_padding_mask=None):
        """
        Args:
            tgt: Target sequence (seq_len, batch_size)
            memory: Encoder output (seq_len, batch_size, embed_dim) or (batch_size, embed_dim)
            tgt_mask: Target mask
            tgt_key_padding_mask: Padding mask
        Returns:
            output: (seq_len, batch_size, vocab_size)
        """
        # Word embedding
        tgt = self.embedding(tgt) * math.sqrt(self.embed_dim)  # (seq_len, batch_size, embed_dim)
        tgt = self.dropout(tgt)
        
        # Positional encoding
        tgt = self.pos_encoder(tgt)  # (seq_len, batch_size, embed_dim)
        
        # If memory is 2D, expand to 3D
        # TransformerDecoder expects memory format (seq_len, batch_size, embed_dim), batch_first=False
        if memory.dim() == 2:
            # (batch_size, embed_dim) -> (1, batch_size, embed_dim)
            # Ensure format: first transpose to (batch_size, 1, embed_dim), then to (1, batch_size, embed_dim)
            batch_size, embed_dim = memory.shape
            memory = memory.unsqueeze(1)  # (batch_size, embed_dim) -> (batch_size, 1, embed_dim)
            memory = memory.transpose(0, 1)  # (batch_size, 1, embed_dim) -> (1, batch_size, embed_dim)
        elif memory.dim() != 3:
            raise ValueError(f"memory must be 2D or 3D, but got {memory.dim()}D, shape: {memory.shape}")
        
        # Ensure memory is 3D with correct format: (seq_len, batch_size, embed_dim)
        assert memory.dim() == 3, f"memory should be 3D, but got {memory.dim()}D, shape: {memory.shape}"
        assert memory.size(1) == tgt.size(1), f"memory batch_size ({memory.size(1)}) must equal tgt batch_size ({tgt.size(1)})"
        
        # Transformer decode
        output = self.transformer_decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask
        )  # (seq_len, batch_size, embed_dim)
        
        # Output layer
        output = self.fc_out(output)  # (seq_len, batch_size, vocab_size)
        
        return output
