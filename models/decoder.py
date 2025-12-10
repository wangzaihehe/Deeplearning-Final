"""
Transformer解码器模块 - 用于生成文本报告
"""
import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """位置编码"""
    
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
    """基于Transformer的文本解码器"""
    
    def __init__(self, vocab_size, embed_dim=512, num_heads=8, num_layers=6, 
                 dim_feedforward=2048, max_seq_length=200, dropout=0.1):
        """
        Args:
            vocab_size: 词汇表大小
            embed_dim: 嵌入维度
            num_heads: 注意力头数
            num_layers: Transformer层数
            dim_feedforward: 前馈网络维度
            max_seq_length: 最大序列长度
            dropout: Dropout率
        """
        super(TextDecoder, self).__init__()
        
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size
        
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # 位置编码
        self.pos_encoder = PositionalEncoding(embed_dim, max_seq_length)
        
        # Transformer解码器层
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # 输出层
        self.fc_out = nn.Linear(embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, tgt, memory, tgt_mask=None, tgt_key_padding_mask=None):
        """
        Args:
            tgt: 目标序列 (seq_len, batch_size)
            memory: 编码器输出 (seq_len, batch_size, embed_dim) 或 (batch_size, embed_dim)
            tgt_mask: 目标掩码
            tgt_key_padding_mask: 填充掩码
        Returns:
            output: (seq_len, batch_size, vocab_size)
        """
        # 词嵌入
        tgt = self.embedding(tgt) * math.sqrt(self.embed_dim)  # (seq_len, batch_size, embed_dim)
        tgt = self.dropout(tgt)
        
        # 位置编码
        tgt = self.pos_encoder(tgt)  # (seq_len, batch_size, embed_dim)
        
        # 如果memory是2D，需要扩展为3D
        # TransformerDecoder期望memory格式为(seq_len, batch_size, embed_dim)，batch_first=False
        if memory.dim() == 2:
            # (batch_size, embed_dim) -> (1, batch_size, embed_dim)
            # 确保格式: 先转置为(batch_size, 1, embed_dim)，再转置为(1, batch_size, embed_dim)
            batch_size, embed_dim = memory.shape
            memory = memory.unsqueeze(1)  # (batch_size, embed_dim) -> (batch_size, 1, embed_dim)
            memory = memory.transpose(0, 1)  # (batch_size, 1, embed_dim) -> (1, batch_size, embed_dim)
        elif memory.dim() != 3:
            raise ValueError(f"memory必须是2D或3D，但得到了{memory.dim()}D，形状: {memory.shape}")
        
        # 确保memory是3D且格式正确: (seq_len, batch_size, embed_dim)
        assert memory.dim() == 3, f"memory应该是3D，但得到了{memory.dim()}D，形状: {memory.shape}"
        assert memory.size(1) == tgt.size(1), f"memory的batch_size ({memory.size(1)}) 必须等于tgt的batch_size ({tgt.size(1)})"
        
        # Transformer解码
        output = self.transformer_decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask
        )  # (seq_len, batch_size, embed_dim)
        
        # 输出层
        output = self.fc_out(output)  # (seq_len, batch_size, vocab_size)
        
        return output

