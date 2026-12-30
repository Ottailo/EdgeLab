# EdgeLab

Quantitative backtest integrity, leakage prevention, and risk-simulation CLI.

## What It Does

* `purged-cv`: Splits time-series datasets into purged and embargoed folds so overlapping labels never leak into validation.
* `cpcv`: Generates Combinatorial Purged Cross-Validation paths and computes Probability of Backtest Overfitting (PBO).
* `dsr`: Calculates the Deflated Sharpe Ratio adjusted for non-normal returns and multiple testing trials.
* `metrics`: Computes Sortino, Calmar, max drawdown, profit factor, and trade expectancy from return or trade logs.
* `risk-sim`: Simulates volume-sensitive slippage, margin maintenance, and 3-state (`active`/`reducing`/`halted`) drawdown circuit-breakers before live deployment.
* `ohlc-audit`: Validates OHLC bars for monotonic timestamps, zero duplicates, and high/low invariants.
* `mc-perm`: Runs a seeded Monte Carlo permutation significance test against random noise.

## Usage

```bash
python edgelab.py purged-cv --samples 1000 --splits 5 --embargo 0.02
python edgelab.py cpcv --splits 6 --test-splits 2 --purge 5
python edgelab.py metrics --file ./returns.json
python edgelab.py risk-sim --file ./trades.json --max-dd 0.03
```

## Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```
