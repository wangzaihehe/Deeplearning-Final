"""
CNN Encoder Module - For extracting features from X-ray images
Using ResNet as backbone
"""
import torch
import torch.nn as nn
import torchvision.models as models


class ImageEncoder(nn.Module):
    """Image Encoder: Extract image features using pretrained ResNet"""
    
    def __init__(self, embed_dim=512, trainable=False):
        """
        Args:
            embed_dim: Output feature dimension
            trainable: Whether to fine-tune ResNet parameters
        """
        super(ImageEncoder, self).__init__()
        
        # Use pretrained ResNet50
        resnet = models.resnet50(pretrained=True)
        
        # Remove final fully connected layer and average pooling layer
        modules = list(resnet.children())[:-2]
        self.cnn = nn.Sequential(*modules)
        
        # Add adaptive pooling layer to convert feature map to fixed size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))
        
        # Map ResNet features to embed_dim dimension
        self.fc = nn.Linear(2048 * 7 * 7, embed_dim)
        self.dropout = nn.Dropout(0.5)
        
        # Set whether ResNet parameters are trainable
        for param in self.cnn.parameters():
            param.requires_grad = trainable
    
    def forward(self, images):
        """
        Args:
            images: (batch_size, 3, 224, 224)
        Returns:
            features: (batch_size, embed_dim)
        """
        # Extract CNN features
        with torch.set_grad_enabled(self.training):
            features = self.cnn(images)  # (batch_size, 2048, H, W)
        
        # Adaptive pooling
        features = self.adaptive_pool(features)  # (batch_size, 2048, 7, 7)
        
        # Flatten
        features = features.view(features.size(0), -1)  # (batch_size, 2048*7*7)
        
        # Map to embed_dim dimension
        features = self.fc(features)  # (batch_size, embed_dim)
        features = self.dropout(features)
        
        return features
