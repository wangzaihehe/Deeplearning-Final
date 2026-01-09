"""
Unit tests for evaluation metrics
"""
import pytest
import torch
from utils.metrics import (
    calculate_bleu,
    calculate_bleu_batch,
    calculate_rouge_l,
    indices_to_text,
    calculate_metrics_batch
)


class TestCalculateBLEU:
    """Test suite for BLEU score calculation"""
    
    def test_bleu_identical_texts(self):
        """Test BLEU score for identical texts"""
        reference = "The patient has no acute cardiopulmonary disease"
        candidate = "The patient has no acute cardiopulmonary disease"
        
        bleu = calculate_bleu(reference, candidate)
        # Identical texts should have high BLEU score (close to 1.0)
        assert bleu > 0.9
        assert 0.0 <= bleu <= 1.0
    
    def test_bleu_similar_texts(self):
        """Test BLEU score for similar texts"""
        reference = "The patient has no acute cardiopulmonary disease"
        candidate = "Patient has no acute cardiopulmonary disease"
        
        bleu = calculate_bleu(reference, candidate)
        assert 0.0 <= bleu <= 1.0
        assert bleu > 0.5  # Should be reasonably high
    
    def test_bleu_different_texts(self):
        """Test BLEU score for different texts"""
        reference = "The patient has no acute cardiopulmonary disease"
        candidate = "Normal chest X-ray with clear lungs"
        
        bleu = calculate_bleu(reference, candidate)
        assert 0.0 <= bleu <= 1.0
        # Different texts should have lower BLEU
        assert bleu < 0.5
    
    def test_bleu_empty_candidate(self):
        """Test BLEU score with empty candidate"""
        reference = "The patient has no acute cardiopulmonary disease"
        candidate = ""
        
        bleu = calculate_bleu(reference, candidate)
        assert 0.0 <= bleu <= 1.0
        # Empty candidate should have very low BLEU
        assert bleu < 0.1
    
    def test_bleu_empty_reference(self):
        """Test BLEU score with empty reference"""
        reference = ""
        candidate = "The patient has no acute cardiopulmonary disease"
        
        bleu = calculate_bleu(reference, candidate)
        assert 0.0 <= bleu <= 1.0
    
    def test_bleu_medical_terminology(self):
        """Test BLEU score with medical terminology"""
        reference = "Cardiomegaly with pulmonary edema and pleural effusion"
        candidate = "Cardiomegaly with pulmonary edema"
        
        bleu = calculate_bleu(reference, candidate)
        assert 0.0 <= bleu <= 1.0
        # Should recognize partial match
        assert bleu > 0.3
    
    def test_bleu_case_insensitive(self):
        """Test that BLEU is case insensitive"""
        reference = "The Patient Has No Acute Cardiopulmonary Disease"
        candidate = "the patient has no acute cardiopulmonary disease"
        
        bleu = calculate_bleu(reference, candidate)
        # Case differences shouldn't affect score much
        assert bleu > 0.8


class TestCalculateBLEUBatch:
    """Test suite for batch BLEU calculation"""
    
    def test_bleu_batch_identical(self):
        """Test batch BLEU with identical texts"""
        references = [
            "The patient has no acute cardiopulmonary disease",
            "Normal chest X-ray"
        ]
        candidates = [
            "The patient has no acute cardiopulmonary disease",
            "Normal chest X-ray"
        ]
        
        avg_bleu = calculate_bleu_batch(references, candidates)
        assert 0.0 <= avg_bleu <= 1.0
        assert avg_bleu > 0.9
    
    def test_bleu_batch_mixed(self):
        """Test batch BLEU with mixed quality predictions"""
        references = [
            "The patient has no acute cardiopulmonary disease",
            "Normal chest X-ray"
        ]
        candidates = [
            "The patient has no acute cardiopulmonary disease",  # Good
            "Abnormal findings"  # Poor
        ]
        
        avg_bleu = calculate_bleu_batch(references, candidates)
        assert 0.0 <= avg_bleu <= 1.0
        # Should be between good and poor scores
        assert 0.3 < avg_bleu < 0.9
    
    def test_bleu_batch_empty(self):
        """Test batch BLEU with empty lists"""
        avg_bleu = calculate_bleu_batch([], [])
        assert avg_bleu == 0.0
    
    def test_bleu_batch_different_lengths(self):
        """Test batch BLEU with different length texts"""
        references = [
            "Short text",
            "This is a much longer reference text with many more words"
        ]
        candidates = [
            "Short text",
            "This is a much longer candidate text with many more words"
        ]
        
        avg_bleu = calculate_bleu_batch(references, candidates)
        assert 0.0 <= avg_bleu <= 1.0


class TestCalculateROUGEL:
    """Test suite for ROUGE-L score calculation"""
    
    def test_rouge_l_identical_texts(self):
        """Test ROUGE-L for identical texts"""
        reference = "The patient has no acute cardiopulmonary disease"
        candidate = "The patient has no acute cardiopulmonary disease"
        
        rouge = calculate_rouge_l(reference, candidate)
        assert 0.0 <= rouge <= 1.0
        # Identical texts should have ROUGE-L = 1.0
        assert rouge > 0.9
    
    def test_rouge_l_partial_match(self):
        """Test ROUGE-L for partial matches"""
        reference = "The patient has no acute cardiopulmonary disease"
        candidate = "Patient has no acute disease"
        
        rouge = calculate_rouge_l(reference, candidate)
        assert 0.0 <= rouge <= 1.0
        # Should have reasonable score for partial match
        assert rouge > 0.4
    
    def test_rouge_l_different_texts(self):
        """Test ROUGE-L for different texts"""
        reference = "The patient has no acute cardiopulmonary disease"
        candidate = "Normal chest X-ray with clear lungs"
        
        rouge = calculate_rouge_l(reference, candidate)
        assert 0.0 <= rouge <= 1.0
        # Different texts should have lower ROUGE-L
        assert rouge < 0.5
    
    def test_rouge_l_empty_candidate(self):
        """Test ROUGE-L with empty candidate"""
        reference = "The patient has no acute cardiopulmonary disease"
        candidate = ""
        
        rouge = calculate_rouge_l(reference, candidate)
        assert rouge == 0.0
    
    def test_rouge_l_empty_reference(self):
        """Test ROUGE-L with empty reference"""
        reference = ""
        candidate = "The patient has no acute cardiopulmonary disease"
        
        rouge = calculate_rouge_l(reference, candidate)
        assert rouge == 0.0
    
    def test_rouge_l_common_subsequence(self):
        """Test ROUGE-L finds longest common subsequence"""
        reference = "A B C D E F"
        candidate = "A X B Y C Z D"
        
        rouge = calculate_rouge_l(reference, candidate)
        assert 0.0 <= rouge <= 1.0
        # Should find common subsequence A B C D
        assert rouge > 0.0
    
    def test_rouge_l_medical_terminology(self):
        """Test ROUGE-L with medical terminology"""
        reference = "Cardiomegaly with pulmonary edema and pleural effusion"
        candidate = "Cardiomegaly pulmonary edema pleural effusion"
        
        rouge = calculate_rouge_l(reference, candidate)
        assert 0.0 <= rouge <= 1.0
        # Should recognize common medical terms
        assert rouge > 0.5


class TestIndicesToText:
    """Test suite for indices to text conversion"""
    
    def test_indices_to_text_basic(self):
        """Test basic indices to text conversion"""
        vocab = {
            'hello': 0,
            'world': 1,
            'test': 2,
            '<PAD>': 3,
            '<START>': 4,
            '<END>': 5,
            '<UNK>': 6
        }
        
        indices = [4, 0, 1, 5, 3, 3]  # START, hello, world, END, PAD, PAD
        text = indices_to_text(indices, vocab, end_idx=5)
        
        assert text == "hello world"
        assert '<START>' not in text
        assert '<END>' not in text
        assert '<PAD>' not in text
    
    def test_indices_to_text_with_unk(self):
        """Test indices to text with unknown tokens"""
        vocab = {
            'hello': 0,
            'world': 1,
            '<PAD>': 2,
            '<START>': 3,
            '<END>': 4,
            '<UNK>': 5
        }
        
        indices = [3, 0, 5, 1, 4]  # START, hello, UNK, world, END
        text = indices_to_text(indices, vocab, end_idx=4)
        
        # UNK tokens should be skipped
        assert 'hello' in text
        assert 'world' in text
    
    def test_indices_to_text_tensor(self):
        """Test indices to text with tensor input"""
        vocab = {
            'hello': 0,
            'world': 1,
            '<PAD>': 2,
            '<START>': 3,
            '<END>': 4
        }
        
        indices = torch.tensor([3, 0, 1, 4, 2])
        text = indices_to_text(indices, vocab, end_idx=4)
        
        assert text == "hello world"
    
    def test_indices_to_text_reverse_vocab(self):
        """Test indices to text with reverse vocabulary (idx -> word)"""
        reverse_vocab = {
            0: 'hello',
            1: 'world',
            2: '<PAD>',
            3: '<START>',
            4: '<END>'
        }
        
        indices = [3, 0, 1, 4]
        text = indices_to_text(indices, reverse_vocab, end_idx=4)
        
        assert text == "hello world"
    
    def test_indices_to_text_early_end(self):
        """Test indices to text stops at end token"""
        vocab = {
            'hello': 0,
            'world': 1,
            'test': 2,
            '<PAD>': 3,
            '<START>': 4,
            '<END>': 5
        }
        
        indices = [4, 0, 5, 1, 2, 3]  # END token in middle
        text = indices_to_text(indices, vocab, end_idx=5)
        
        assert text == "hello"
        assert 'world' not in text
        assert 'test' not in text


class TestCalculateMetricsBatch:
    """Test suite for batch metrics calculation"""
    
    def test_calculate_metrics_batch_basic(self):
        """Test basic batch metrics calculation"""
        vocab = {
            'the': 0,
            'patient': 1,
            'has': 2,
            'no': 3,
            'acute': 4,
            '<PAD>': 5,
            '<START>': 6,
            '<END>': 7,
            '<UNK>': 8
        }
        
        predictions = [
            [6, 0, 1, 2, 3, 4, 7],  # START, the, patient, has, no, acute, END
            [6, 0, 1, 7]  # START, the, patient, END
        ]
        references = [
            "the patient has no acute",
            "the patient"
        ]
        
        metrics = calculate_metrics_batch(predictions, references, vocab)
        
        assert 'bleu' in metrics
        assert 'rouge_l' in metrics
        assert 'bleu_scores' in metrics
        assert 'rouge_scores' in metrics
        assert 'predictions' in metrics
        
        assert len(metrics['bleu_scores']) == 2
        assert len(metrics['rouge_scores']) == 2
        assert len(metrics['predictions']) == 2
        
        assert 0.0 <= metrics['bleu'] <= 1.0
        assert 0.0 <= metrics['rouge_l'] <= 1.0
    
    def test_calculate_metrics_batch_empty(self):
        """Test batch metrics with empty inputs"""
        vocab = {'<PAD>': 0, '<START>': 1, '<END>': 2}
        
        metrics = calculate_metrics_batch([], [], vocab)
        
        assert metrics['bleu'] == 0.0
        assert metrics['rouge_l'] == 0.0
        assert metrics['bleu_scores'] == []
        assert metrics['rouge_scores'] == []
        assert metrics['predictions'] == []
    
    def test_calculate_metrics_batch_predictions_format(self):
        """Test that predictions are converted to text correctly"""
        vocab = {
            'hello': 0,
            'world': 1,
            '<PAD>': 2,
            '<START>': 3,
            '<END>': 4
        }
        
        predictions = [[3, 0, 1, 4]]
        references = ["hello world"]
        
        metrics = calculate_metrics_batch(predictions, references, vocab)
        
        assert len(metrics['predictions']) == 1
        assert metrics['predictions'][0] == "hello world"
