# Pull Request: Add Unit Test Suite

## Summary

This PR adds a unit test suite for the core components of the system, bringing overall coverage to 80%+.  
The suite includes around 80 test cases covering model components, data loading utilities, and evaluation metrics.

## Motivation

The goal of this change is to improve reliability and make future refactoring safer.  
Tests focus on the most critical code paths that directly affect model behavior and evaluation results.

Coverage is intentionally capped at ~80%. The remaining uncovered lines are mostly edge cases or non-critical paths where additional tests would add limited value.

## Scope

Covered:
- Model components (encoder, decoder, full model)
- Data loading utilities (vocabulary, tokenization, padding/truncation)
- Evaluation metrics (BLEU, ROUGE-L, text conversion)

Out of scope:
- End-to-end integration tests (already covered by existing scripts)
- Performance benchmarks
- Large-scale dataset processing
- Visualization and plotting

## Design Notes

- Tests are written using pytest.
- One test file per module for clarity.
- Shared fixtures and setup are defined in `conftest.py`.

## Files Changed

Added:
- `tests/test_encoder.py`
- `tests/test_decoder.py`
- `tests/test_model.py`
- `tests/test_data_loader.py`
- `tests/test_metrics.py`
- `tests/conftest.py`
- `pytest.ini`

Updated:
- `requirements.txt`

## How to Run

```bash
pip install -r requirements.txt
pytest
