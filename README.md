<p align="center">
  <img src="assets/banner.svg" alt="EdgeLab Quant Studio Banner" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-2.0.0-22c55e?style=flat-square" alt="Version 2.0.0" />
  <img src="https://img.shields.io/badge/tier-audit--studio-4ade80?style=flat-square" alt="Audit Studio" />
  <img src="https://img.shields.io/badge/license-MIT-10b981?style=flat-square" alt="MIT License" />
</p>

# EdgeLab

**Most backtests look great because they leaked the future or overfit fifty parameters.**

Before risking capital or promoting a trading model, **EdgeLab** forces every strategy through purged/embargoed k-fold validation, Combinatorial Purged CV (`CPCV + PBO`), Deflated Sharpe Ratio (`DSR`), Monte Carlo permutation tests, OHLC bar monotonicity checks, and a 3-state drawdown circuit-breaker simulator.

## Quickstart

```bash
git clone https://github.com/Ottailo/EdgeLab.git
cd EdgeLab
python setup/install.py --check
python setup/install.py core
```

## Deterministic Gates (`edgelab.py`)

* `purged-cv` / `cpcv`: Prevents time-series label leakage and computes Probability of Backtest Overfitting (PBO).
* `dsr` / `metrics`: Computes Deflated Sharpe Ratio, Sortino, Calmar, and Expectancy adjusted for multiple testing.
* `mc-perm`: Runs seeded Monte Carlo permutation tests to separate real signal from luck.
* `ohlc-audit` / `risk-sim`: Checks OHLC bar invariants and simulates `active` / `reducing` / `halted` drawdown states.

## Works Anywhere

Core math and gates run on stdlib Python — clone into `~/Downloads/EdgeLab` or any quant workspace and run immediately.

## Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```
