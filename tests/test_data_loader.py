"""
Unit tests for data loading utilities
"""
import os
import json
import tempfile
import pytest
import torch
from PIL import Image
import torchvision.transforms as transforms

from utils.data_loader import MedicalImageDataset, get_data_loaders


class TestMedicalImageDataset:
    """Test suite for MedicalImageDataset"""
    
    def create_temp_data(self, num_samples=5):
        """Helper to create temporary test data"""
        temp_dir = tempfile.mkdtemp()
        json_file = os.path.join(temp_dir, 'test_data.json')
        image_dir = os.path.join(temp_dir, 'images')
        os.makedirs(image_dir, exist_ok=True)
        
        # Create sample data
        data = []
        for i in range(num_samples):
            image_path = f'image_{i}.png'
            # Create a dummy image
            img = Image.new('RGB', (224, 224), color=(i*50, i*50, i*50))
            img.save(os.path.join(image_dir, image_path))
            
            data.append({
                'image_path': image_path,
                'report': f'Test report {i} with medical findings.'
            })
        
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        return temp_dir, json_file, image_dir, data
    
    def test_dataset_initialization(self):
        """Test dataset initialization"""
        temp_dir, json_file, image_dir, _ = self.create_temp_data()
        
        try:
            dataset = MedicalImageDataset(
                image_dir=image_dir,
                report_file=json_file,
                vocab=None,
                max_length=50
            )
            
            assert len(dataset) == 5
            assert dataset.max_length == 50
            assert '<PAD>' in dataset.vocab
            assert '<START>' in dataset.vocab
            assert '<END>' in dataset.vocab
            assert '<UNK>' in dataset.vocab
        finally:
            import shutil
            shutil.rmtree(temp_dir)
    
    def test_dataset_vocab_building(self):
        """Test vocabulary building"""
        temp_dir, json_file, image_dir, _ = self.create_temp_data()
        
        try:
            dataset = MedicalImageDataset(
                image_dir=image_dir,
                report_file=json_file,
                vocab=None,
                max_length=50
            )
            
            # Check that common words are in vocabulary
            assert dataset.vocab_size > 4  # At least special tokens
            assert isinstance(dataset.vocab, dict)
            
            # Check special token indices
            assert dataset.pad_idx == dataset.vocab['<PAD>']
            assert dataset.start_idx == dataset.vocab['<START>']
            assert dataset.end_idx == dataset.vocab['<END>']
            assert dataset.unk_idx == dataset.vocab['<UNK>']
        finally:
            import shutil
            shutil.rmtree(temp_dir)
    
    def test_dataset_with_provided_vocab(self):
        """Test dataset with provided vocabulary"""
        temp_dir, json_file, image_dir, _ = self.create_temp_data()
        
        try:
            # Build vocab from first dataset
            dataset1 = MedicalImageDataset(
                image_dir=image_dir,
                report_file=json_file,
                vocab=None,
                max_length=50
            )
            vocab = dataset1.vocab
            
            # Use same vocab for second dataset
            dataset2 = MedicalImageDataset(
                image_dir=image_dir,
                report_file=json_file,
                vocab=vocab,
                max_length=50
            )
            
            assert dataset2.vocab == vocab
            assert dataset2.vocab_size == len(vocab)
        finally:
            import shutil
            shutil.rmtree(temp_dir)
    
    def test_dataset_getitem(self):
        """Test dataset __getitem__ method"""
        temp_dir, json_file, image_dir, _ = self.create_temp_data()
        
        try:
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor()
            ])
            
            dataset = MedicalImageDataset(
                image_dir=image_dir,
                report_file=json_file,
                vocab=None,
                max_length=50,
                transform=transform
            )
            
            image, text_indices, text = dataset[0]
            
            assert image.shape == (3, 224, 224)
            assert isinstance(text_indices, torch.Tensor)
            assert text_indices.dtype == torch.long
            assert len(text_indices) == 50  # max_length
            assert isinstance(text, str)
        finally:
            import shutil
            shutil.rmtree(temp_dir)
    
    def test_dataset_text_to_indices(self):
        """Test text to indices conversion"""
        temp_dir, json_file, image_dir, _ = self.create_temp_data()
        
        try:
            dataset = MedicalImageDataset(
                image_dir=image_dir,
                report_file=json_file,
                vocab=None,
                max_length=20
            )
            
            text = "test report with medical findings"
            indices = dataset._text_to_indices(text)
            
            assert isinstance(indices, torch.Tensor)
            assert len(indices) == 20
            assert indices[0] == dataset.start_idx
            assert indices[-1] == dataset.end_idx or indices[-1] == dataset.pad_idx
        finally:
            import shutil
            shutil.rmtree(temp_dir)
    
    def test_dataset_text_truncation(self):
        """Test that long text is truncated"""
        temp_dir, json_file, image_dir, _ = self.create_temp_data()
        
        try:
            dataset = MedicalImageDataset(
                image_dir=image_dir,
                report_file=json_file,
                vocab=None,
                max_length=10
            )
            
            # Create a very long text
            long_text = " ".join(["word"] * 100)
            indices = dataset._text_to_indices(long_text)
            
            assert len(indices) == 10
            assert indices[-1] == dataset.end_idx  # Should end with END token
        finally:
            import shutil
            shutil.rmtree(temp_dir)
    
    def test_dataset_text_padding(self):
        """Test that short text is padded"""
        temp_dir, json_file, image_dir, _ = self.create_temp_data()
        
        try:
            dataset = MedicalImageDataset(
                image_dir=image_dir,
                report_file=json_file,
                vocab=None,
                max_length=50
            )
            
            short_text = "short"
            indices = dataset._text_to_indices(short_text)
            
            assert len(indices) == 50
            # Should have padding after END token
            end_idx_pos = (indices == dataset.end_idx).nonzero(as_tuple=True)[0]
            if len(end_idx_pos) > 0:
                assert (indices[end_idx_pos[0]+1:] == dataset.pad_idx).all()
        finally:
            import shutil
            shutil.rmtree(temp_dir)
    
    def test_dataset_missing_image(self):
        """Test handling of missing images"""
        temp_dir = tempfile.mkdtemp()
        json_file = os.path.join(temp_dir, 'test_data.json')
        image_dir = os.path.join(temp_dir, 'images')
        os.makedirs(image_dir, exist_ok=True)
        
        try:
            # Create data with non-existent image
            data = [{
                'image_path': 'nonexistent.png',
                'report': 'Test report'
            }]
            
            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump(data, f)
            
            dataset = MedicalImageDataset(
                image_dir=image_dir,
                report_file=json_file,
                vocab=None,
                max_length=50
            )
            
            # Should return black image when image doesn't exist
            image, _, _ = dataset[0]
            assert image is not None
        finally:
            import shutil
            shutil.rmtree(temp_dir)
    
    def test_dataset_different_splits(self):
        """Test dataset with different split names"""
        temp_dir, json_file, image_dir, _ = self.create_temp_data()
        
        try:
            for split in ['train', 'val', 'test']:
                dataset = MedicalImageDataset(
                    image_dir=image_dir,
                    report_file=json_file,
                    vocab=None,
                    max_length=50,
                    split=split
                )
                assert dataset.split == split
        finally:
            import shutil
            shutil.rmtree(temp_dir)


class TestGetDataLoaders:
    """Test suite for get_data_loaders function"""
    
    def create_temp_data_files(self):
        """Helper to create temporary train/val/test files"""
        temp_dir = tempfile.mkdtemp()
        image_dir = os.path.join(temp_dir, 'images')
        os.makedirs(image_dir, exist_ok=True)
        
        # Create sample images
        for i in range(10):
            img = Image.new('RGB', (224, 224), color=(i*25, i*25, i*25))
            img.save(os.path.join(image_dir, f'image_{i}.png'))
        
        # Create train data
        train_data = [
            {'image_path': f'image_{i}.png', 'report': f'Train report {i}'}
            for i in range(5)
        ]
        train_file = os.path.join(temp_dir, 'train.json')
        with open(train_file, 'w') as f:
            json.dump(train_data, f)
        
        # Create val data
        val_data = [
            {'image_path': f'image_{i+5}.png', 'report': f'Val report {i}'}
            for i in range(3)
        ]
        val_file = os.path.join(temp_dir, 'val.json')
        with open(val_file, 'w') as f:
            json.dump(val_data, f)
        
        # Create test data
        test_data = [
            {'image_path': f'image_{i+8}.png', 'report': f'Test report {i}'}
            for i in range(2)
        ]
        test_file = os.path.join(temp_dir, 'test.json')
        with open(test_file, 'w') as f:
            json.dump(test_data, f)
        
        return temp_dir, image_dir, train_file, val_file, test_file
    
    def test_get_data_loaders_basic(self):
        """Test basic get_data_loaders functionality"""
        temp_dir, image_dir, train_file, val_file, test_file = self.create_temp_data_files()
        
        try:
            train_loader, val_loader, test_loader, vocab = get_data_loaders(
                image_dir=image_dir,
                train_file=train_file,
                val_file=val_file,
                test_file=test_file,
                batch_size=2,
                max_length=50,
                num_workers=0  # Use 0 for testing to avoid multiprocessing issues
            )
            
            assert train_loader is not None
            assert val_loader is not None
            assert test_loader is not None
            assert vocab is not None
            assert len(vocab) > 0
            
            # Check that all loaders use the same vocabulary
            assert val_loader.dataset.vocab == vocab
            assert test_loader.dataset.vocab == vocab
        finally:
            import shutil
            shutil.rmtree(temp_dir)
    
    def test_get_data_loaders_without_test(self):
        """Test get_data_loaders without test file"""
        temp_dir, image_dir, train_file, val_file, _ = self.create_temp_data_files()
        
        try:
            train_loader, val_loader, test_loader, vocab = get_data_loaders(
                image_dir=image_dir,
                train_file=train_file,
                val_file=val_file,
                test_file=None,
                batch_size=2,
                max_length=50,
                num_workers=0
            )
            
            assert train_loader is not None
            assert val_loader is not None
            assert test_loader is None
        finally:
            import shutil
            shutil.rmtree(temp_dir)
    
    def test_get_data_loaders_batch_iteration(self):
        """Test that data loaders can iterate over batches"""
        temp_dir, image_dir, train_file, val_file, test_file = self.create_temp_data_files()
        
        try:
            train_loader, val_loader, test_loader, vocab = get_data_loaders(
                image_dir=image_dir,
                train_file=train_file,
                val_file=val_file,
                test_file=test_file,
                batch_size=2,
                max_length=50,
                num_workers=0
            )
            
            # Test train loader
            batch = next(iter(train_loader))
            images, captions, texts = batch
            assert images.shape[0] <= 2  # batch_size
            assert images.shape[1:] == (3, 224, 224)
            assert captions.shape[0] <= 2
            assert captions.shape[1] == 50  # max_length
            assert len(texts) <= 2
            
            # Test val loader
            batch = next(iter(val_loader))
            images, captions, texts = batch
            assert images.shape[0] <= 2
            
            # Test test loader
            batch = next(iter(test_loader))
            images, captions, texts = batch
            assert images.shape[0] <= 2
        finally:
            import shutil
            shutil.rmtree(temp_dir)
