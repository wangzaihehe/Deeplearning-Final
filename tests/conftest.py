"""
Pytest configuration and shared fixtures
"""
import pytest
import torch
import tempfile
import os
import json
from PIL import Image


@pytest.fixture
def device():
    """Get available device for testing"""
    if torch.backends.mps.is_available():
        return torch.device('mps')
    elif torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')


@pytest.fixture
def sample_images():
    """Create sample image tensors"""
    def _create_images(batch_size=2):
        return torch.randn(batch_size, 3, 224, 224)
    return _create_images


@pytest.fixture
def sample_vocab():
    """Create sample vocabulary"""
    return {
        '<PAD>': 0,
        '<START>': 1,
        '<END>': 2,
        '<UNK>': 3,
        'the': 4,
        'patient': 5,
        'has': 6,
        'no': 7,
        'acute': 8,
        'cardiopulmonary': 9,
        'disease': 10,
        'normal': 11,
        'chest': 12,
        'x-ray': 13
    }


@pytest.fixture
def temp_dir():
    """Create temporary directory for testing"""
    temp = tempfile.mkdtemp()
    yield temp
    import shutil
    shutil.rmtree(temp)


@pytest.fixture
def sample_image_file(temp_dir):
    """Create a sample image file"""
    image_path = os.path.join(temp_dir, 'test_image.png')
    img = Image.new('RGB', (224, 224), color=(128, 128, 128))
    img.save(image_path)
    return image_path


@pytest.fixture
def sample_json_data(temp_dir):
    """Create sample JSON data file"""
    data = [
        {
            'image_path': 'image_0.png',
            'report': 'The patient has no acute cardiopulmonary disease.'
        },
        {
            'image_path': 'image_1.png',
            'report': 'Normal chest X-ray with clear lungs.'
        }
    ]
    
    json_path = os.path.join(temp_dir, 'data.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    return json_path, data
