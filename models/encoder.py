"""
CNN编码器模块 - 用于从X光图像中提取特征
使用ResNet作为backbone
"""
import torch
import torch.nn as nn
import torchvision.models as models


class ImageEncoder(nn.Module):
    """图像编码器：使用预训练的ResNet提取图像特征"""
    
    def __init__(self, embed_dim=512, trainable=False):
        """
        Args:
            embed_dim: 输出特征维度
            trainable: 是否微调ResNet参数
        """
        super(ImageEncoder, self).__init__()
        
        # 使用预训练的ResNet50
        resnet = models.resnet50(pretrained=True)
        
        # 移除最后的全连接层和平均池化层
        modules = list(resnet.children())[:-2]
        self.cnn = nn.Sequential(*modules)
        
        # 添加自适应池化层将特征图转换为固定大小
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))
        
        # 将ResNet特征映射到embed_dim维度
        self.fc = nn.Linear(2048 * 7 * 7, embed_dim)
        self.dropout = nn.Dropout(0.5)
        
        # 设置ResNet参数是否可训练
        for param in self.cnn.parameters():
            param.requires_grad = trainable
    
    def forward(self, images):
        """
        Args:
            images: (batch_size, 3, 224, 224)
        Returns:
            features: (batch_size, embed_dim)
        """
        # 提取CNN特征
        with torch.set_grad_enabled(self.training):
            features = self.cnn(images)  # (batch_size, 2048, H, W)
        
        # 自适应池化
        features = self.adaptive_pool(features)  # (batch_size, 2048, 7, 7)
        
        # 展平
        features = features.view(features.size(0), -1)  # (batch_size, 2048*7*7)
        
        # 映射到embed_dim维度
        features = self.fc(features)  # (batch_size, embed_dim)
        features = self.dropout(features)
        
        return features

