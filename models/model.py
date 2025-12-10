"""
完整的图像到文本生成模型
结合CNN编码器和Transformer解码器
"""
import torch
import torch.nn as nn
from .encoder import ImageEncoder
from .decoder import TextDecoder


class ImageToTextModel(nn.Module):
    """图像到文本生成模型"""
    
    def __init__(self, vocab_size, embed_dim=512, num_heads=8, num_layers=6,
                 dim_feedforward=2048, max_seq_length=200, dropout=0.1, 
                 encoder_trainable=False):
        """
        Args:
            vocab_size: 词汇表大小
            embed_dim: 嵌入维度
            num_heads: 注意力头数
            num_layers: Transformer层数
            dim_feedforward: 前馈网络维度
            max_seq_length: 最大序列长度
            dropout: Dropout率
            encoder_trainable: 是否微调编码器
        """
        super(ImageToTextModel, self).__init__()
        
        self.encoder = ImageEncoder(embed_dim=embed_dim, trainable=encoder_trainable)
        self.decoder = TextDecoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            max_seq_length=max_seq_length,
            dropout=dropout
        )
        
    def forward(self, images, captions=None, teacher_forcing_ratio=0.5):
        """
        Args:
            images: (batch_size, 3, 224, 224)
            captions: (batch_size, seq_len) 训练时提供
            teacher_forcing_ratio: 教师强制比率
        Returns:
            如果提供captions，返回 (seq_len, batch_size, vocab_size)
            否则返回生成序列
        """
        # 编码图像
        image_features = self.encoder(images)  # (batch_size, embed_dim)
        
        if captions is not None:
            # 训练模式：使用teacher forcing
            # 将captions转置为 (seq_len, batch_size)
            captions = captions.transpose(0, 1)
            
            # 生成掩码
            tgt_mask = self.generate_square_subsequent_mask(captions.size(0))
            tgt_mask = tgt_mask.to(captions.device)
            
            # 解码
            output = self.decoder(
                tgt=captions,
                memory=image_features,
                tgt_mask=tgt_mask
            )
            return output
        else:
            # 推理模式：自回归生成
            return self.generate(image_features, max_length=200)
    
    def generate(self, image_features, max_length=200, start_token=1, end_token=2):
        """
        自回归生成文本
        Args:
            image_features: (batch_size, embed_dim)
            max_length: 最大生成长度
            start_token: 开始标记
            end_token: 结束标记
        Returns:
            generated_sequences: (batch_size, seq_len)
        """
        batch_size = image_features.size(0)
        device = image_features.device
        
        # 初始化序列（开始标记）
        generated = torch.full((batch_size, 1), start_token, dtype=torch.long, device=device)
        
        for _ in range(max_length - 1):
            # 转置为 (seq_len, batch_size)
            tgt = generated.transpose(0, 1)
            
            # 生成掩码
            tgt_mask = self.generate_square_subsequent_mask(tgt.size(0))
            tgt_mask = tgt_mask.to(tgt.device)
            
            # 解码
            # image_features格式: (batch_size, embed_dim)
            # decoder内部会处理为(1, batch_size, embed_dim)
            output = self.decoder(
                tgt=tgt,
                memory=image_features,
                tgt_mask=tgt_mask
            )  # (seq_len, batch_size, vocab_size)
            
            # 获取最后一个时间步的预测
            next_token_logits = output[-1, :, :]  # (batch_size, vocab_size)
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)  # (batch_size, 1)
            
            # 添加到序列
            generated = torch.cat([generated, next_token], dim=1)
            
            # 如果所有序列都生成了结束标记，提前停止
            if (next_token == end_token).all():
                break
        
        return generated
    
    def generate_square_subsequent_mask(self, sz):
        """生成因果掩码（防止看到未来信息）"""
        mask = torch.triu(torch.ones(sz, sz), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask

