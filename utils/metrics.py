"""
Evaluation Metrics Module
Including BLEU score, loss, etc.
"""
import torch
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize
import nltk
import re

# Download necessary NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)


def calculate_bleu(reference, candidate):
    """
    Calculate BLEU score
    Args:
        reference: Reference text (string)
        candidate: Candidate text (string)
    Returns:
        BLEU score
    """
    try:
        # Tokenize
        ref_tokens = word_tokenize(reference.lower())
        cand_tokens = word_tokenize(candidate.lower())
        
        # Use smoothing function
        smoothing = SmoothingFunction().method1
        
        # Calculate BLEU-4
        bleu = sentence_bleu([ref_tokens], cand_tokens, smoothing_function=smoothing)
        return bleu
    except:
        return 0.0


def calculate_bleu_batch(references, candidates):
    """
    Calculate BLEU score for batch
    Args:
        references: List of reference texts
        candidates: List of candidate texts
    Returns:
        Average BLEU score
    """
    bleu_scores = []
    for ref, cand in zip(references, candidates):
        bleu = calculate_bleu(ref, cand)
        bleu_scores.append(bleu)
    
    return sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0.0


def indices_to_text(indices, vocab, end_idx=2):
    """
    Convert index sequence to text
    Args:
        indices: Index tensor or list
        vocab: Reverse vocabulary (idx -> word)
        end_idx: End token index
    Returns:
        Text string
    """
    if isinstance(indices, torch.Tensor):
        indices = indices.cpu().numpy().tolist()
    
    # Create reverse vocabulary
    if not isinstance(vocab, dict) or not all(isinstance(k, int) for k in vocab.keys()):
        # If vocab is word->idx, need to reverse
        reverse_vocab = {v: k for k, v in vocab.items()}
    else:
        reverse_vocab = vocab
    
    words = []
    for idx in indices:
        if idx == end_idx:
            break
        if idx in reverse_vocab:
            word = reverse_vocab[idx]
            if word not in ['<PAD>', '<START>', '<END>', '<UNK>']:
                words.append(word)
    
    return ' '.join(words)


def calculate_rouge_l(reference, candidate):
    """
    Calculate ROUGE-L score (Longest Common Subsequence)
    Args:
        reference: Reference text
        candidate: Candidate text
    Returns:
        ROUGE-L score
    """
    def lcs(x, y):
        """Longest Common Subsequence"""
        m, n = len(x), len(y)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if x[i-1] == y[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        return dp[m][n]
    
    try:
        ref_tokens = word_tokenize(reference.lower())
        cand_tokens = word_tokenize(candidate.lower())
        
        if len(ref_tokens) == 0 or len(cand_tokens) == 0:
            return 0.0
        
        lcs_length = lcs(ref_tokens, cand_tokens)
        
        precision = lcs_length / len(cand_tokens) if len(cand_tokens) > 0 else 0.0
        recall = lcs_length / len(ref_tokens) if len(ref_tokens) > 0 else 0.0
        
        if precision + recall == 0:
            return 0.0
        
        f1 = 2 * precision * recall / (precision + recall)
        return f1
    except:
        return 0.0


def calculate_metrics_batch(predictions, references, vocab):
    """
    Calculate all metrics for batch
    Args:
        predictions: List of predicted index sequences
        references: List of reference texts
        vocab: Vocabulary
    Returns:
        Dictionary containing various metrics
    """
    # Convert predictions to text
    pred_texts = [indices_to_text(pred, vocab) for pred in predictions]
    
    # Calculate BLEU
    bleu_scores = [calculate_bleu(ref, pred) for ref, pred in zip(references, pred_texts)]
    avg_bleu = sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0.0
    
    # Calculate ROUGE-L
    rouge_scores = [calculate_rouge_l(ref, pred) for ref, pred in zip(references, pred_texts)]
    avg_rouge = sum(rouge_scores) / len(rouge_scores) if rouge_scores else 0.0
    
    return {
        'bleu': avg_bleu,
        'rouge_l': avg_rouge,
        'bleu_scores': bleu_scores,
        'rouge_scores': rouge_scores,
        'predictions': pred_texts
    }
