# EdgeLab

Deterministic quantitative validation studio: purged K-fold, CPCV+PBO, Deflated Sharpe Ratio, OHLC audit, Monte Carlo permutation, and 3-state risk simulation (`edgelab.py`).

## Quickstart

```bash
python setup/install.py --check
python setup/install.py core
```

## Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```
