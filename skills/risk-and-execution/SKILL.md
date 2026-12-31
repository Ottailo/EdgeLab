---
name: risk-and-execution
description: Audit OHLC bar monotonicity, slippage friction, and 3-state RiskEngine drawdown halts with edgelab.py.
---

# Risk & Execution Skill

## Workflow
1. Run `python edgelab.py ohlc-audit` on historical bar datasets before simulation.
2. Run `python edgelab.py risk-sim` to validate `active` / `reducing` / `halted` drawdown circuit breakers.
