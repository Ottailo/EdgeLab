---
name: backtest-integrity
description: Gate trading strategies against time-series leakage and multiple-testing overfitting using purged-cv, cpcv, dsr, and mc-perm.
---

# Backtest Integrity Skill

## Workflow
1. Run `python edgelab.py purged-cv` and `python edgelab.py cpcv` to verify PBO and embargoed splits.
2. Run `python edgelab.py dsr` and `python edgelab.py mc-perm` before accepting any backtest Sharpe.
