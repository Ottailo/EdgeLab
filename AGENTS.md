# AGENTS.md — EdgeLab Quantitative Validation Studio

You are working inside **EdgeLab**, a quantitative backtest integrity, purged CV / CPCV+PBO, Deflated Sharpe Ratio, OHLC monotonicity, and 3-state risk simulation studio.

## Golden Rules

1. **Prevent leakage before trusting any backtest.** Run `edgelab.py purged-cv`, `cpcv`, `dsr`, and `mc-perm`.
2. **Audit data & execution friction.** Run `ohlc-audit` and `risk-sim` before live deployment.
3. **Never vendor upstream repositories.** Keep AGPL/LGPL upstream references external; `edgelab.py` is clean-room MIT.

## Task-to-Tool Routing

| What you need | Primary Tool(s) | Skill |
| --- | --- | --- |
| Purged K-fold, CPCV+PBO, DSR & MC permutation | `edgelab.py` | `skills/backtest-integrity/SKILL.md` |
| OHLC invariants, slippage & 3-state RiskEngine | `edgelab.py` | `skills/risk-and-execution/SKILL.md` |
