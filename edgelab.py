#!/usr/bin/env python3
"""EdgeLab: Quantitative validation, Deflated Sharpe Ratio, and risk circuit-breaker CLI."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from itertools import combinations
from math import comb
from pathlib import Path
from typing import Any

_EULER_GAMMA = 0.5772156649015329
_STD_NORM = statistics.NormalDist(0.0, 1.0)


def _load_numeric_series(raw: str) -> list[float]:
    """Load a 1-D numeric series from inline comma-separated values or a JSON/CSV file."""
    candidate = Path(raw)
    if candidate.exists() and candidate.is_file():
        text = candidate.read_text(encoding="utf-8-sig").strip()
        if candidate.suffix.lower() == ".json":
            data = json.loads(text)
            if isinstance(data, dict):
                for key in ("returns", "equity", "values", "series"):
                    if key in data and isinstance(data[key], list):
                        data = data[key]
                        break
            if not isinstance(data, list):
                raise ValueError(f"Expected JSON list in {candidate}")
            return [float(x) for x in data]
        if candidate.suffix.lower() == ".csv":
            values: list[float] = []
            with candidate.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.reader(fh)
                for row in reader:
                    if not row:
                        continue
                    cell = row[-1].strip()
                    try:
                        values.append(float(cell))
                    except ValueError:
                        continue
            if not values:
                raise ValueError(f"No numeric values found in {candidate}")
            return values
        return [float(x.strip()) for x in text.replace("\n", ",").split(",") if x.strip()]
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def purged_kfold_splits(
    n_samples: int,
    n_splits: int = 5,
    purge_gap: int = 0,
    embargo_obs: int | None = None,
    embargo_pct: float = 0.0,
) -> dict[str, Any]:
    """Generate purged and embargoed k-fold splits with zero train/test overlap."""
    if n_samples < 2:
        raise ValueError(f"n_samples must be >= 2, got {n_samples}")
    if n_splits < 2 or n_splits > n_samples:
        raise ValueError(f"n_splits must be in [2, {n_samples}], got {n_splits}")
    if purge_gap < 0:
        raise ValueError(f"purge_gap must be >= 0, got {purge_gap}")
    if embargo_obs is not None and embargo_obs < 0:
        raise ValueError(f"embargo_obs must be >= 0, got {embargo_obs}")
    if not 0.0 <= embargo_pct <= 1.0:
        raise ValueError(f"embargo_pct must be in [0, 1], got {embargo_pct}")

    embargo = embargo_obs if embargo_obs is not None else math.floor(n_samples * embargo_pct)
    base_size, rem = divmod(n_samples, n_splits)
    folds: list[dict[str, Any]] = []
    start = 0

    for fold_id in range(n_splits):
        size = base_size + (1 if fold_id < rem else 0)
        end = start + size
        test_idx = list(range(start, end))

        purge_start = max(0, start - purge_gap)
        purge_end = min(n_samples, end + purge_gap)
        embargo_end = min(n_samples, purge_end + embargo)

        train_idx: list[int] = []
        purged_count = 0
        embargoed_count = 0
        for idx in range(n_samples):
            if start <= idx < end:
                continue
            if purge_start <= idx < start or end <= idx < purge_end:
                purged_count += 1
                continue
            if end <= idx < embargo_end:
                embargoed_count += 1
                continue
            train_idx.append(idx)

        overlap = set(train_idx).intersection(test_idx)
        folds.append(
            {
                "fold": fold_id,
                "train_count": len(train_idx),
                "test_count": len(test_idx),
                "purged_count": purged_count,
                "embargoed_count": embargoed_count,
                "overlap_violations": len(overlap),
                "train_indices": train_idx,
                "test_indices": test_idx,
            }
        )
        start = end

    return {
        "n_samples": n_samples,
        "n_splits": n_splits,
        "purge_gap": purge_gap,
        "embargo_obs": embargo,
        "total_overlap_violations": sum(f["overlap_violations"] for f in folds),
        "splits": folds,
    }


def _contiguous_blocks(n_samples: int, n_splits: int) -> list[list[int]]:
    """Partition [0, n_samples) into n_splits contiguous index blocks."""
    base_size, rem = divmod(n_samples, n_splits)
    blocks: list[list[int]] = []
    start = 0
    for i in range(n_splits):
        size = base_size + (1 if i < rem else 0)
        end = start + size
        blocks.append(list(range(start, end)))
        start = end
    return blocks


def _purge_and_embargo_train(
    n_samples: int,
    test_blocks: list[list[int]],
    purge_gap: int,
    embargo_obs: int,
) -> tuple[list[int], list[int], int, int]:
    """Compute leak-free train/test indices with purge and embargo around each test block."""
    test_set: set[int] = set()
    purged_set: set[int] = set()
    embargo_set: set[int] = set()

    for block in test_blocks:
        if not block:
            continue
        b_start, b_end = block[0], block[-1] + 1
        test_set.update(block)
        for idx in range(max(0, b_start - purge_gap), b_start):
            purged_set.add(idx)
        post_purge_end = min(n_samples, b_end + purge_gap)
        for idx in range(b_end, post_purge_end):
            purged_set.add(idx)
        for idx in range(post_purge_end, min(n_samples, post_purge_end + embargo_obs)):
            embargo_set.add(idx)

    purged_only = purged_set - test_set
    embargo_only = embargo_set - test_set - purged_only
    excluded = test_set | purged_only | embargo_only
    train_idx = [i for i in range(n_samples) if i not in excluded]
    test_idx = sorted(test_set)
    return train_idx, test_idx, len(purged_only), len(embargo_only)


def cpcv_splits(
    n_samples: int,
    n_splits: int = 6,
    n_test_splits: int = 2,
    purge_gap: int = 0,
    embargo_pct: float = 0.0,
) -> dict[str, Any]:
    """Generate Combinatorial Purged Cross-Validation (CPCV) folds and path count."""
    if n_samples < 2:
        raise ValueError(f"n_samples must be >= 2, got {n_samples}")
    if n_splits < 2 or n_splits > n_samples:
        raise ValueError(f"n_splits must be in [2, {n_samples}], got {n_splits}")
    if n_test_splits < 1 or n_test_splits >= n_splits:
        raise ValueError(f"n_test_splits must be in [1, {n_splits - 1}], got {n_test_splits}")
    if purge_gap < 0:
        raise ValueError(f"purge_gap must be >= 0, got {purge_gap}")
    if not 0.0 <= embargo_pct <= 1.0:
        raise ValueError(f"embargo_pct must be in [0, 1], got {embargo_pct}")

    embargo_obs = math.floor(n_samples * embargo_pct)
    blocks = _contiguous_blocks(n_samples, n_splits)
    folds: list[dict[str, Any]] = []

    for fold_id, combo in enumerate(combinations(range(n_splits), n_test_splits)):
        chosen_blocks = [blocks[g] for g in combo]
        train_idx, test_idx, purged_count, embargoed_count = _purge_and_embargo_train(
            n_samples, chosen_blocks, purge_gap, embargo_obs
        )
        overlap = set(train_idx).intersection(test_idx)
        folds.append(
            {
                "fold": fold_id,
                "test_groups": list(combo),
                "train_count": len(train_idx),
                "test_count": len(test_idx),
                "purged_count": purged_count,
                "embargoed_count": embargoed_count,
                "overlap_violations": len(overlap),
                "train_indices": train_idx,
                "test_indices": test_idx,
            }
        )

    return {
        "n_samples": n_samples,
        "n_splits": n_splits,
        "n_test_splits": n_test_splits,
        "n_folds": comb(n_splits, n_test_splits),
        "n_paths": comb(n_splits - 1, n_test_splits - 1),
        "purge_gap": purge_gap,
        "embargo_pct": embargo_pct,
        "embargo_obs": embargo_obs,
        "total_overlap_violations": sum(f["overlap_violations"] for f in folds),
        "splits": folds,
    }


def _plain_sharpe(values: list[float]) -> float:
    """Compute plain sample Sharpe (mean / std with ddof=1), returning 0.0 on degenerate slices."""
    if len(values) < 2:
        return 0.0
    if max(values) == min(values):
        return 0.0
    std = statistics.stdev(values)
    if std <= 0.0 or not math.isfinite(std):
        return 0.0
    return statistics.mean(values) / std


def _average_ranks(values: list[float]) -> list[float]:
    """Compute 1-based average ranks (matching scipy.stats.rankdata average method)."""
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def compute_pbo(
    returns_matrix: list[list[float]],
    n_splits: int = 8,
    purge_gap: int = 0,
    embargo_pct: float = 0.0,
) -> dict[str, Any]:
    """Estimate Probability of Backtest Overfitting (PBO) via CSCV."""
    if n_splits < 2 or n_splits % 2 != 0:
        raise ValueError(f"n_splits must be even and >= 2 for CSCV PBO, got {n_splits}")
    if not returns_matrix or len(returns_matrix) < 2:
        raise ValueError("returns_matrix must contain at least 2 configurations")
    n_obs = len(returns_matrix[0])
    if n_obs < n_splits:
        raise ValueError(f"n_obs={n_obs} must be >= n_splits={n_splits}")
    for row in returns_matrix:
        if len(row) != n_obs:
            raise ValueError("All configuration return series must have identical length")
        if any(not math.isfinite(x) for x in row):
            raise ValueError("returns_matrix contains non-finite values")

    n_configs = len(returns_matrix)
    embargo_obs = math.floor(n_obs * embargo_pct)
    blocks = _contiguous_blocks(n_obs, n_splits)
    n_test_groups = n_splits // 2

    logits: list[float] = []
    is_best_scores: list[float] = []
    oos_best_scores: list[float] = []
    dropped = 0

    for oos_combo in combinations(range(n_splits), n_test_groups):
        chosen_blocks = [blocks[g] for g in oos_combo]
        is_idx, oos_idx, _, _ = _purge_and_embargo_train(n_obs, chosen_blocks, purge_gap, embargo_obs)
        if not is_idx or not oos_idx:
            dropped += 1
            continue
        is_perf = [_plain_sharpe([returns_matrix[c][i] for i in is_idx]) for c in range(n_configs)]
        oos_perf = [_plain_sharpe([returns_matrix[c][i] for i in oos_idx]) for c in range(n_configs)]
        best_cfg = max(range(n_configs), key=lambda c: is_perf[c])
        ranks = _average_ranks(oos_perf)
        omega = ranks[best_cfg] / (n_configs + 1.0)
        logit = math.log(omega / (1.0 - omega))
        logits.append(logit)
        is_best_scores.append(is_perf[best_cfg])
        oos_best_scores.append(oos_perf[best_cfg])

    if not logits:
        raise ValueError("All CSCV combinations had empty IS/OOS sets after purge/embargo")

    pbo = sum(1 for l in logits if l < 0.0) / len(logits)
    mean_is = statistics.mean(is_best_scores)
    mean_oos = statistics.mean(oos_best_scores)
    var_is = sum((x - mean_is) ** 2 for x in is_best_scores) / len(is_best_scores)
    if var_is > 0.0 and len(is_best_scores) > 1:
        cov = sum((x - mean_is) * (y - mean_oos) for x, y in zip(is_best_scores, oos_best_scores)) / len(is_best_scores)
        slope: float | None = round(cov / var_is, 6)
    else:
        slope = None

    return {
        "n_configs": n_configs,
        "n_observations": n_obs,
        "n_splits": n_splits,
        "n_combos": len(logits),
        "dropped_combos": dropped,
        "pbo": round(pbo, 6),
        "overfit_logit_fraction": round(pbo, 6),
        "is_oos_slope": slope,
        "logits": [round(l, 6) for l in logits],
    }


def _sharpe_moments(returns: list[float]) -> tuple[float, float, float]:
    """Compute (sr_hat, sample_skew, sample_kurtosis_non_excess) for returns."""
    n = len(returns)
    if n < 2:
        raise ValueError(f"returns must have at least 2 observations, got {n}")
    if any(not math.isfinite(x) for x in returns):
        raise ValueError("returns contains non-finite values")
    mean = sum(returns) / n
    diffs = [x - mean for x in returns]
    m2 = sum(d * d for d in diffs) / n
    if m2 <= 0.0:
        raise ValueError("returns has zero variance; Sharpe ratio is undefined")
    std = math.sqrt(m2)
    sr_hat = mean / std

    if n >= 3:
        m3 = sum(d ** 3 for d in diffs) / n
        skew_biased = m3 / (std ** 3)
        gamma3 = skew_biased * math.sqrt(n * (n - 1)) / (n - 2)
    else:
        gamma3 = 0.0

    if n >= 4:
        m4 = sum(d ** 4 for d in diffs) / n
        excess_biased = (m4 / (m2 * m2)) - 3.0
        excess_unbiased = ((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * excess_biased + 6.0)
        gamma4 = excess_unbiased + 3.0
    else:
        gamma4 = 3.0

    return sr_hat, gamma3, gamma4


def compute_dsr(
    returns: list[float],
    n_trials: int = 1,
    var_sharpe: float = 0.0,
    bars_per_year: int | None = None,
    threshold: float = 0.95,
) -> dict[str, Any]:
    """Compute Probabilistic Sharpe Ratio (PSR) and Deflated Sharpe Ratio (DSR)."""
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if var_sharpe < 0.0 or not math.isfinite(var_sharpe):
        raise ValueError(f"var_sharpe must be finite and >= 0, got {var_sharpe}")
    if bars_per_year is not None and bars_per_year < 1:
        raise ValueError(f"bars_per_year must be >= 1, got {bars_per_year}")

    sr_hat, gamma3, gamma4 = _sharpe_moments(returns)
    n = len(returns)
    denom_sq = 1.0 - gamma3 * sr_hat + ((gamma4 - 1.0) / 4.0) * (sr_hat ** 2)
    if denom_sq <= 0.0 or not math.isfinite(denom_sq):
        raise ValueError(f"PSR denominator squared must be positive, got {denom_sq}")
    denom = math.sqrt(denom_sq)

    psr_zero = _STD_NORM.cdf((sr_hat * math.sqrt(n - 1)) / denom)

    if n_trials == 1:
        expected_max_z = 0.0
    else:
        p1 = 1.0 - (1.0 / n_trials)
        p2 = 1.0 - (1.0 / (n_trials * math.e))
        expected_max_z = (1.0 - _EULER_GAMMA) * _STD_NORM.inv_cdf(p1) + _EULER_GAMMA * _STD_NORM.inv_cdf(p2)

    effective_var = var_sharpe / bars_per_year if bars_per_year else var_sharpe
    sr_star = math.sqrt(effective_var) * expected_max_z
    dsr = _STD_NORM.cdf(((sr_hat - sr_star) * math.sqrt(n - 1)) / denom)

    return {
        "n_observations": n,
        "n_trials": n_trials,
        "sr_hat": round(sr_hat, 6),
        "skew": round(gamma3, 6),
        "kurtosis": round(gamma4, 6),
        "expected_max_z": round(expected_max_z, 6),
        "sr_star": round(sr_star, 6),
        "psr_vs_zero": round(psr_zero, 6),
        "dsr": round(dsr, 6),
        "threshold": threshold,
        "passed": dsr >= threshold,
    }


def simulate_risk(
    equity: list[float] | None = None,
    state_path: str | None = None,
    max_drawdown_pct: float = 5.0,
    slippage_bps: float = 0.0,
    commission_bps: float = 0.0,
    trades: int = 0,
    order_qty: float = 0.0,
    bar_volume: float = 0.0,
    maintenance_margin: float = 0.0,
) -> dict[str, Any]:
    """Evaluate drawdown, 3-state circuit-breaker, volume-impact slippage, and margin maintenance."""
    reasons: list[str] = []
    if state_path:
        state_file = Path(state_path)
        if not state_file.exists():
            return {
                "safe_to_trade": False,
                "circuit_breaker_tripped": True,
                "trading_state": "halted",
                "reasons": [f"Missing kill_switch state file: {state_path}"],
            }
        state = json.loads(state_file.read_text(encoding="utf-8-sig"))
        tripped = bool(state.get("is_tripped", False))
        trading_state = str(state.get("trading_state") or ("halted" if tripped else "active")).lower()
        cur_dd = float(state.get("current_drawdown_pct", 0.0))
        limit_dd = float(state.get("max_tolerable_drawdown_pct", max_drawdown_pct))
        if tripped or trading_state == "halted":
            tripped = True
            trading_state = "halted"
            reasons.append(state.get("trip_reason") or "kill_switch is_tripped=true / halted")
        elif trading_state == "reducing":
            reasons.append("trading_state=reducing: only reduce_only exit orders permitted")
        if cur_dd >= limit_dd:
            tripped = True
            trading_state = "halted"
            reasons.append(f"current_drawdown_pct {cur_dd:.2f}% >= limit {limit_dd:.2f}%")
        return {
            "safe_to_trade": not tripped and trading_state == "active",
            "reduce_only_allowed": trading_state in {"active", "reducing"},
            "trading_state": trading_state,
            "circuit_breaker_tripped": tripped,
            "current_drawdown_pct": round(cur_dd, 4),
            "max_drawdown_limit_pct": round(limit_dd, 4),
            "reasons": reasons,
        }

    if not equity or len(equity) < 2:
        raise ValueError("Provide --equity with at least 2 values or --state PATH")
    if any(x <= 0.0 or not math.isfinite(x) for x in equity):
        raise ValueError("All equity values must be finite and > 0")

    effective_slippage_bps = slippage_bps
    if order_qty > 0 and bar_volume > 0 and order_qty > 0.25 * bar_volume:
        excess_ratio = (order_qty / (0.25 * bar_volume)) - 1.0
        effective_slippage_bps += min(50.0, excess_ratio * 5.0)

    friction_per_trade = (effective_slippage_bps + commission_bps) / 10000.0
    n_trades = trades if trades > 0 else max(0, len(equity) - 1)
    adjusted_equity = [equity[0]]
    cumulative_friction_pct = 0.0

    for i in range(1, len(equity)):
        step_ret = (equity[i] / equity[i - 1]) - 1.0
        step_friction = friction_per_trade if i <= n_trades else 0.0
        cumulative_friction_pct += step_friction * 100.0
        adjusted_equity.append(adjusted_equity[-1] * (1.0 + step_ret - step_friction))

    peak = adjusted_equity[0]
    max_dd = 0.0
    for val in adjusted_equity:
        if val > peak:
            peak = val
        dd = ((peak - val) / peak) * 100.0
        if dd > max_dd:
            max_dd = dd

    current_dd = ((peak - adjusted_equity[-1]) / peak) * 100.0
    net_return_pct = ((adjusted_equity[-1] / adjusted_equity[0]) - 1.0) * 100.0
    tripped = max_dd >= max_drawdown_pct
    if tripped:
        reasons.append(f"max_drawdown_pct {max_dd:.2f}% >= limit {max_drawdown_pct:.2f}%")
    if maintenance_margin > 0 and adjusted_equity[-1] <= maintenance_margin:
        tripped = True
        reasons.append(f"final_equity {adjusted_equity[-1]:.2f} <= maintenance_margin {maintenance_margin:.2f} (liquidation)")

    return {
        "safe_to_trade": not tripped,
        "trading_state": "halted" if tripped else "active",
        "circuit_breaker_tripped": tripped,
        "initial_equity": round(adjusted_equity[0], 4),
        "final_equity": round(adjusted_equity[-1], 4),
        "net_return_pct": round(net_return_pct, 4),
        "max_drawdown_pct": round(max_dd, 4),
        "current_drawdown_pct": round(current_dd, 4),
        "max_drawdown_limit_pct": round(max_drawdown_pct, 4),
        "effective_slippage_bps": round(effective_slippage_bps, 4),
        "total_friction_bps": round((effective_slippage_bps + commission_bps) * n_trades, 4),
        "cumulative_friction_pct": round(cumulative_friction_pct, 4),
        "reasons": reasons,
    }


def _load_metrics_input(raw: str, kind: str = "auto") -> tuple[str, list[float]]:
    """Load returns or trade PnLs from inline CSV, JSON, or CSV file."""
    candidate = Path(raw)
    if candidate.exists() and candidate.is_file() and candidate.suffix.lower() == ".json":
        data = json.loads(candidate.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            if "trades" in data and isinstance(data["trades"], list) and (kind in ("auto", "trades")):
                vals: list[float] = []
                for item in data["trades"]:
                    if isinstance(item, dict):
                        for k in ("pnl", "return", "profit", "net_pnl"):
                            if k in item:
                                vals.append(float(item[k]))
                                break
                    else:
                        vals.append(float(item))
                return "trades" if kind == "auto" else kind, vals
            for key in ("returns", "values", "series"):
                if key in data and isinstance(data[key], list):
                    return ("returns" if kind == "auto" else kind), [float(x) for x in data[key]]
        if isinstance(data, list):
            if data and isinstance(data[0], dict):
                vals = []
                for item in data:
                    for k in ("pnl", "return", "profit", "net_pnl"):
                        if k in item:
                            vals.append(float(item[k]))
                            break
                return ("trades" if kind == "auto" else kind), vals
            return ("returns" if kind == "auto" else kind), [float(x) for x in data]
        raise ValueError(f"Unsupported JSON structure in {candidate}")
    series = _load_numeric_series(raw)
    return ("returns" if kind == "auto" else kind), series


def compute_metrics(
    series: list[float],
    kind: str = "returns",
    risk_free: float = 0.0,
    target_return: float = 0.0,
    periods_per_year: int = 252,
) -> dict[str, Any]:
    """Compute Sortino, Calmar, Max Drawdown, Profit Factor, and Expectancy."""
    if not series or len(series) < 2:
        raise ValueError(f"series must have at least 2 observations, got {len(series)}")
    if any(not math.isfinite(x) for x in series):
        raise ValueError("series contains non-finite values")
    if periods_per_year < 1:
        raise ValueError(f"periods_per_year must be >= 1, got {periods_per_year}")

    n = len(series)
    mean_val = sum(series) / n

    if kind == "trades":
        equity = [1.0]
        for pnl in series:
            equity.append(equity[-1] + pnl)
    else:
        equity = [1.0]
        for r in series:
            equity.append(equity[-1] * (1.0 + r))

    peak = equity[0]
    max_dd = 0.0
    for val in equity:
        if val > peak:
            peak = val
        if peak > 0.0:
            dd = ((peak - val) / peak) * 100.0
            if dd > max_dd:
                max_dd = dd

    excess = [x - risk_free for x in series]
    downside_sq = [min(0.0, x - target_return) ** 2 for x in series]
    downside_dev = math.sqrt(sum(downside_sq) / n)
    if downside_dev > 0.0:
        sortino: float | None = round((statistics.mean(excess) / downside_dev) * math.sqrt(periods_per_year), 6)
    else:
        sortino = None

    if kind == "trades":
        annualized_return = mean_val * periods_per_year
    else:
        final_eq = equity[-1]
        if final_eq > 0.0:
            annualized_return = (final_eq ** (periods_per_year / n)) - 1.0
        else:
            annualized_return = mean_val * periods_per_year

    calmar: float | None = round(annualized_return / (max_dd / 100.0), 6) if max_dd > 0.0 else None

    wins = [x for x in series if x > 0.0]
    losses = [x for x in series if x < 0.0]
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor: float | None = round(gross_profit / gross_loss, 6) if gross_loss > 0.0 else None

    win_rate = len(wins) / n
    loss_rate = len(losses) / n
    avg_win = (gross_profit / len(wins)) if wins else 0.0
    avg_loss = (sum(losses) / len(losses)) if losses else 0.0
    expectancy = (win_rate * avg_win) + (loss_rate * avg_loss)

    return {
        "kind": kind,
        "n_observations": n,
        "periods_per_year": periods_per_year,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "max_drawdown_pct": round(max_dd, 6),
        "profit_factor": profit_factor,
        "expectancy": round(expectancy, 6),
        "win_rate": round(win_rate, 6),
        "avg_win": round(avg_win, 6),
        "avg_loss": round(avg_loss, 6),
        "annualized_return": round(annualized_return, 6),
    }


def _load_returns_matrix(path: str) -> list[list[float]]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(data, dict) and "returns_matrix" in data:
        data = data["returns_matrix"]
    if not isinstance(data, list) or not data or not isinstance(data[0], list):
        raise ValueError(f"Expected 2D list of returns in {path}")
    return [[float(x) for x in row] for row in data]


def audit_ohlc_bars(path: str) -> dict[str, Any]:
    """Verify OHLC bar JSON/CSV for monotonic timestamps, zero duplicates, and high/low invariants."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
        bars = raw.get("bars", raw) if isinstance(raw, dict) else raw
    else:
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            bars = list(csv.DictReader(fh))

    violations: list[str] = []
    prev_ts: float | None = None
    for idx, bar in enumerate(bars):
        o = float(bar["open"])
        h = float(bar["high"])
        l = float(bar["low"])
        c = float(bar["close"])
        if not all(math.isfinite(v) for v in (o, h, l, c)):
            violations.append(f"Bar {idx}: non-finite OHLC value")
            continue
        if h < max(o, l, c):
            violations.append(f"Bar {idx}: high {h} < max(open, low, close)")
        if l > min(o, h, c):
            violations.append(f"Bar {idx}: low {l} > min(open, high, close)")
        ts_val = bar["ts"] if "ts" in bar else bar.get("timestamp")
        if ts_val is not None and ts_val != "":
            ts = float(ts_val)
            if prev_ts is not None and ts <= prev_ts:
                violations.append(f"Bar {idx}: non-monotonic or duplicate timestamp {ts} <= {prev_ts}")
            prev_ts = ts

    return {"ok": len(violations) == 0, "bars_checked": len(bars), "violations": violations}


def run_mc_permutation(series: list[float], n_perms: int = 500, seed: int = 42, alpha: float = 0.05) -> dict[str, Any]:
    """Monte Carlo sign-flip / permutation test for edge significance vs random noise."""
    if len(series) < 5:
        raise ValueError("mc-perm requires at least 5 observations")
    rng = random.Random(seed)
    obs_mean = sum(series) / len(series)
    obs_std = statistics.stdev(series) if len(series) > 1 else 0.0
    obs_score = (obs_mean / obs_std) if obs_std > 0 else obs_mean

    exceed = 0
    for _ in range(n_perms):
        flipped = [x if rng.random() >= 0.5 else -x for x in series]
        m = sum(flipped) / len(flipped)
        s = statistics.stdev(flipped) if len(flipped) > 1 else 0.0
        score = (m / s) if s > 0 else m
        if score >= obs_score:
            exceed += 1

    p_value = round((exceed + 1) / (n_perms + 1), 6)
    return {
        "passed": p_value <= alpha,
        "p_value": p_value,
        "alpha": alpha,
        "n_perms": n_perms,
        "seed": seed,
        "observed_score": round(obs_score, 6),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="edgelab", description="EdgeLab quantitative verification CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cv = sub.add_parser("purged-cv", help="Purged and embargoed k-fold splitter")
    p_cv.add_argument("--n-samples", type=int, required=True, help="Total number of observations")
    p_cv.add_argument("--n-splits", type=int, default=5, help="Number of folds (default: 5)")
    p_cv.add_argument("--purge-gap", type=int, default=0, help="Purge gap in observations around test fold")
    p_cv.add_argument("--embargo-obs", type=int, default=None, help="Post-test embargo observations")
    p_cv.add_argument("--embargo-pct", type=float, default=0.01, help="Post-test embargo fraction (default: 0.01)")

    p_cpcv = sub.add_parser("cpcv", help="Combinatorial Purged Cross-Validation + PBO")
    p_cpcv.add_argument("--n-samples", type=int, default=None, help="Total number of observations")
    p_cpcv.add_argument("--n-splits", type=int, default=6, help="Number of contiguous group blocks (default: 6)")
    p_cpcv.add_argument("--n-test-splits", type=int, default=2, help="Number of test blocks per fold (default: 2)")
    p_cpcv.add_argument("--purge-gap", type=int, default=0, help="Purge gap in observations around each test block")
    p_cpcv.add_argument("--embargo-pct", type=float, default=0.01, help="Post-test embargo fraction (default: 0.01)")
    p_cpcv.add_argument("--returns-matrix", default=None, help="Optional JSON 2D array (n_configs, n_obs) for PBO")

    p_metrics = sub.add_parser("metrics", help="Sortino, Calmar, Max Drawdown, Profit Factor, and Expectancy")
    p_metrics.add_argument("--input", required=True, help="Comma-separated values or path to JSON/CSV")
    p_metrics.add_argument("--kind", choices=("auto", "returns", "trades"), default="auto", help="Series type")
    p_metrics.add_argument("--risk-free", type=float, default=0.0, help="Per-period risk-free rate")
    p_metrics.add_argument("--target-return", type=float, default=0.0, help="Minimum acceptable return for Sortino")
    p_metrics.add_argument("--periods-per-year", type=int, default=252, help="Periods per year (default: 252)")

    p_dsr = sub.add_parser("dsr", help="Deflated Sharpe Ratio calculator")
    p_dsr.add_argument("--returns", required=True, help="Comma-separated returns or path to JSON/CSV")
    p_dsr.add_argument("--n-trials", type=int, default=1, help="Number of independent trials tested")
    p_dsr.add_argument("--var-sharpe", type=float, default=0.0, help="Variance of trial Sharpe ratios")
    p_dsr.add_argument("--bars-per-year", type=int, default=None, help="Bars per year if var-sharpe is annualised")
    p_dsr.add_argument("--threshold", type=float, default=0.95, help="DSR pass threshold (default: 0.95)")
    p_dsr.add_argument("--gate", action="store_true", help="Exit 1 if DSR < threshold")

    p_risk = sub.add_parser("risk-sim", help="Drawdown, slippage, and circuit-breaker check")
    p_risk.add_argument("--equity", default=None, help="Comma-separated equity curve or path to JSON/CSV")
    p_risk.add_argument("--state", default=None, help="Path to kill_switch.json state file")
    p_risk.add_argument("--max-drawdown-pct", type=float, default=5.0, help="Max tolerable drawdown %% (default: 5.0)")
    p_risk.add_argument("--slippage-bps", type=float, default=0.0, help="Slippage per trade in bps")
    p_risk.add_argument("--commission-bps", type=float, default=0.0, help="Commission per trade in bps")
    p_risk.add_argument("--trades", type=int, default=0, help="Number of trades to apply friction to")
    p_risk.add_argument("--order-qty", type=float, default=0.0, help="Order quantity for volume-impact slippage")
    p_risk.add_argument("--bar-volume", type=float, default=0.0, help="Bar volume for volume-impact slippage")
    p_risk.add_argument("--maintenance-margin", type=float, default=0.0, help="Maintenance margin liquidation floor")

    p_ohlc = sub.add_parser("ohlc-audit", help="Audit OHLC bars for monotonic timestamps and high/low invariants")
    p_ohlc.add_argument("--input", required=True, help="Path to OHLC JSON or CSV")

    p_mc = sub.add_parser("mc-perm", help="Monte Carlo permutation significance test on returns/trades")
    p_mc.add_argument("--input", required=True, help="Comma-separated values or path to JSON/CSV")
    p_mc.add_argument("--n-perms", type=int, default=500)
    p_mc.add_argument("--seed", type=int, default=42)
    p_mc.add_argument("--alpha", type=float, default=0.05)
    p_mc.add_argument("--gate", action="store_true", help="Exit 1 if p_value > alpha")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "purged-cv":
            result = purged_kfold_splits(
                n_samples=args.n_samples,
                n_splits=args.n_splits,
                purge_gap=args.purge_gap,
                embargo_obs=args.embargo_obs,
                embargo_pct=args.embargo_pct,
            )
            print(json.dumps(result, indent=2))
            return 0 if result["total_overlap_violations"] == 0 else 1

        if args.command == "cpcv":
            matrix = _load_returns_matrix(args.returns_matrix) if args.returns_matrix else None
            n_samples = args.n_samples if args.n_samples is not None else (len(matrix[0]) if matrix else None)
            if n_samples is None:
                raise ValueError("Provide --n-samples or --returns-matrix PATH")
            result = cpcv_splits(
                n_samples=n_samples,
                n_splits=args.n_splits,
                n_test_splits=args.n_test_splits,
                purge_gap=args.purge_gap,
                embargo_pct=args.embargo_pct,
            )
            if matrix is not None:
                pbo_splits = args.n_splits if args.n_splits % 2 == 0 else max(2, args.n_splits - 1)
                result["pbo_analysis"] = compute_pbo(
                    matrix,
                    n_splits=pbo_splits,
                    purge_gap=args.purge_gap,
                    embargo_pct=args.embargo_pct,
                )
            print(json.dumps(result, indent=2))
            return 0 if result["total_overlap_violations"] == 0 else 1

        if args.command == "metrics":
            inferred_kind, series = _load_metrics_input(args.input, kind=args.kind)
            result = compute_metrics(
                series=series,
                kind=inferred_kind,
                risk_free=args.risk_free,
                target_return=args.target_return,
                periods_per_year=args.periods_per_year,
            )
            print(json.dumps(result, indent=2))
            return 0

        if args.command == "dsr":
            returns = _load_numeric_series(args.returns)
            result = compute_dsr(
                returns=returns,
                n_trials=args.n_trials,
                var_sharpe=args.var_sharpe,
                bars_per_year=args.bars_per_year,
                threshold=args.threshold,
            )
            print(json.dumps(result, indent=2))
            if args.gate and not result["passed"]:
                return 1
            return 0

        if args.command == "risk-sim":
            equity = _load_numeric_series(args.equity) if args.equity else None
            result = simulate_risk(
                equity=equity,
                state_path=args.state,
                max_drawdown_pct=args.max_drawdown_pct,
                slippage_bps=args.slippage_bps,
                commission_bps=args.commission_bps,
                trades=args.trades,
                order_qty=args.order_qty,
                bar_volume=args.bar_volume,
                maintenance_margin=args.maintenance_margin,
            )
            print(json.dumps(result, indent=2))
            return 0 if result["safe_to_trade"] else 1

        if args.command == "ohlc-audit":
            result = audit_ohlc_bars(args.input)
            print(json.dumps(result, indent=2))
            return 0 if result["ok"] else 1

        if args.command == "mc-perm":
            series = _load_numeric_series(args.input)
            result = run_mc_permutation(series, n_perms=args.n_perms, seed=args.seed, alpha=args.alpha)
            print(json.dumps(result, indent=2))
            return 1 if (args.gate and not result["passed"]) else 0
    except (ValueError, json.JSONDecodeError, OSError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
