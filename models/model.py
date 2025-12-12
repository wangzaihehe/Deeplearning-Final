"""
Complete Image-to-Text Generation Model
Combining CNN Encoder and Transformer Decoder
"""
import torch
import torch.nn as nn
from .encoder import ImageEncoder
from .decoder import TextDecoder


class ImageToTextModel(nn.Module):
    """Image to Text Generation Model"""
    
    def __init__(self, vocab_size, embed_dim=512, num_heads=8, num_layers=6,
                 dim_feedforward=2048, max_seq_length=200, dropout=0.1, 
                 encoder_trainable=False):
        """
        Args:
            vocab_size: Vocabulary size
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            num_layers: Number of Transformer layers
            dim_feedforward: Feed-forward network dimension
            max_seq_length: Maximum sequence length
            dropout: Dropout rate
            encoder_trainable: Whether to fine-tune encoder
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
            captions: (batch_size, seq_len) provided during training
            teacher_forcing_ratio: Teacher forcing ratio
        Returns:
            If captions provided, returns (seq_len, batch_size, vocab_size)
            Otherwise returns generated sequence
        """
        # Encode image
        image_features = self.encoder(images)  # (batch_size, embed_dim)
        
        if captions is not None:
            # Training mode: use teacher forcing
            # Transpose captions to (seq_len, batch_size)
            captions = captions.transpose(0, 1)
            
            # Generate mask
            tgt_mask = self.generate_square_subsequent_mask(captions.size(0))
            tgt_mask = tgt_mask.to(captions.device)
            
            # Decode
            output = self.decoder(
                tgt=captions,
                memory=image_features,
                tgt_mask=tgt_mask
            )
            return output
        else:
            # Inference mode: autoregressive generation
            return self.generate(image_features, max_length=200)
    
    def generate(self, image_features, max_length=200, start_token=1, end_token=2,
                 temperature=1.0, top_k=50, repetition_penalty=1.2):
        """
        Autoregressive text generation (with sampling strategy to avoid repetition)
        Args:
            image_features: (batch_size, embed_dim)
            max_length: Maximum generation length
            start_token: Start token
            end_token: End token
            temperature: Sampling temperature (>1 more random, <1 more deterministic)
            top_k: Only sample from top k most likely tokens
            repetition_penalty: Repetition penalty coefficient (>1 penalizes repetition)
        Returns:
            generated_sequences: (batch_size, seq_len)
        """
        batch_size = image_features.size(0)
        device = image_features.device
        
        # Initialize sequence (start token)
        generated = torch.full((batch_size, 1), start_token, dtype=torch.long, device=device)
        
        for _ in range(max_length - 1):
            # Transpose to (seq_len, batch_size)
            tgt = generated.transpose(0, 1)
            
            # Generate mask
            tgt_mask = self.generate_square_subsequent_mask(tgt.size(0))
            tgt_mask = tgt_mask.to(tgt.device)
            
            # Decode
            output = self.decoder(
                tgt=tgt,
                memory=image_features,
                tgt_mask=tgt_mask
            )  # (seq_len, batch_size, vocab_size)
            
            # Get prediction for last time step
            next_token_logits = output[-1, :, :]  # (batch_size, vocab_size)
            
            # Apply repetition penalty
            if repetition_penalty != 1.0:
                for i in range(batch_size):
                    for token_id in set(generated[i].tolist()):
                        next_token_logits[i, token_id] /= repetition_penalty
            
            # Apply temperature
            if temperature != 1.0:
                next_token_logits = next_token_logits / temperature
            
            # Top-k sampling
            if top_k > 0:
                # Set non-top-k logits to negative infinity
                top_k_logits, top_k_indices = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
                next_token_logits_filtered = torch.full_like(next_token_logits, float('-inf'))
                next_token_logits_filtered.scatter_(1, top_k_indices, top_k_logits)
                next_token_logits = next_token_logits_filtered
            
            # Sample
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (batch_size, 1)
            
            # Add to sequence
            generated = torch.cat([generated, next_token], dim=1)
            
            # Stop early if all sequences have generated end token
            if (next_token == end_token).all():
                break
        
        return generated
    
    def generate_square_subsequent_mask(self, sz):
        """Generate causal mask (prevent looking at future information)"""
        mask = torch.triu(torch.ones(sz, sz), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask
