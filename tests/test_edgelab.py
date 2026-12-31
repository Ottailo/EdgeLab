import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import edgelab  # noqa: E402


class TestEdgeLab(unittest.TestCase):
    def test_purged_cv_enforces_purge_and_embargo(self) -> None:
        res = edgelab.purged_kfold_splits(n_samples=20, n_splits=4, purge_gap=1, embargo_obs=2)
        self.assertEqual(res["total_overlap_violations"], 0)
        self.assertEqual(len(res["splits"]), 4)
        # Fold 0 test is [0..4], so index 5 is purged and 6,7 are embargoed
        fold0 = res["splits"][0]
        self.assertEqual(fold0["test_indices"], [0, 1, 2, 3, 4])
        self.assertNotIn(5, fold0["train_indices"])
        self.assertNotIn(6, fold0["train_indices"])
        self.assertNotIn(7, fold0["train_indices"])
        self.assertIn(8, fold0["train_indices"])

    def test_dsr_single_trial_matches_psr_and_deflates_multiple_trials(self) -> None:
        returns = [0.012, 0.008, 0.015, -0.003, 0.011, 0.009, 0.014, 0.006, 0.01, 0.013]
        single = edgelab.compute_dsr(returns, n_trials=1, var_sharpe=0.0, threshold=0.95)
        self.assertEqual(single["expected_max_z"], 0.0)
        self.assertAlmostEqual(single["dsr"], single["psr_vs_zero"], places=6)
        self.assertTrue(single["passed"])

        multi = edgelab.compute_dsr(returns, n_trials=50, var_sharpe=0.5, threshold=0.95)
        self.assertGreater(multi["expected_max_z"], 2.0)
        self.assertLess(multi["dsr"], single["dsr"])

    def test_risk_sim_drawdown_and_friction(self) -> None:
        safe = edgelab.simulate_risk(
            equity=[10000.0, 10100.0, 10050.0, 10200.0],
            max_drawdown_pct=5.0,
            slippage_bps=2.0,
            commission_bps=3.0,
        )
        self.assertTrue(safe["safe_to_trade"])
        self.assertFalse(safe["circuit_breaker_tripped"])
        self.assertLess(safe["final_equity"], 10200.0)

        tripped = edgelab.simulate_risk(
            equity=[10000.0, 10500.0, 9400.0],
            max_drawdown_pct=5.0,
        )
        self.assertFalse(tripped["safe_to_trade"])
        self.assertTrue(tripped["circuit_breaker_tripped"])
        self.assertGreaterEqual(tripped["max_drawdown_pct"], 10.0)

    def test_risk_sim_kill_switch_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ks = Path(tmp) / "kill_switch.json"
            ks.write_text(json.dumps({"is_tripped": True, "trip_reason": "Daily loss exceeded"}), encoding="utf-8")
            res = edgelab.simulate_risk(state_path=str(ks))
            self.assertFalse(res["safe_to_trade"])
            self.assertTrue(res["circuit_breaker_tripped"])

    def test_cli_subcommands(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "edgelab.py"), "purged-cv", "--n-samples", "15", "--n-splits", "3", "--purge-gap", "1"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["total_overlap_violations"], 0)

    def test_cpcv_generates_combinations_and_enforces_purge_embargo(self) -> None:
        res = edgelab.cpcv_splits(n_samples=24, n_splits=6, n_test_splits=2, purge_gap=1, embargo_pct=0.05)
        self.assertEqual(res["n_folds"], 15)
        self.assertEqual(res["n_paths"], 5)
        self.assertEqual(res["total_overlap_violations"], 0)
        self.assertEqual(res["embargo_obs"], 1)
        fold0 = res["splits"][0]
        self.assertEqual(fold0["test_groups"], [0, 1])
        self.assertEqual(fold0["test_indices"], list(range(0, 8)))
        self.assertNotIn(8, fold0["train_indices"])
        self.assertNotIn(9, fold0["train_indices"])
        self.assertIn(10, fold0["train_indices"])

    def test_pbo_detects_overfit_vs_consistent_configs(self) -> None:
        # Config 0 is positive in first half, negative in second half; Config 1 is opposite
        # Plus a consistently strong Config 2
        good_matrix = [
            [0.02, 0.021, 0.019, 0.022, 0.02, 0.018, 0.021, 0.02, 0.019, 0.022, 0.02, 0.021, 0.019, 0.02, 0.022, 0.02],
            [-0.01, -0.012, -0.008, -0.011, -0.01, -0.009, -0.012, -0.01, -0.009, -0.011, -0.01, -0.012, -0.008, -0.01, -0.011, -0.01],
        ]
        low_pbo = edgelab.compute_pbo(good_matrix, n_splits=4)
        self.assertEqual(low_pbo["n_combos"], 6)
        self.assertLessEqual(low_pbo["pbo"], 0.2)

        # Each config spikes in 1 block and loses in the other 3: IS winner always loses OOS
        overfit_matrix = [
            [0.05, 0.04, -0.02, -0.02, -0.02, -0.02, -0.02, -0.02],
            [-0.02, -0.02, 0.05, 0.04, -0.02, -0.02, -0.02, -0.02],
            [-0.02, -0.02, -0.02, -0.02, 0.05, 0.04, -0.02, -0.02],
            [-0.02, -0.02, -0.02, -0.02, -0.02, -0.02, 0.05, 0.04],
        ]
        high_pbo = edgelab.compute_pbo(overfit_matrix, n_splits=4)
        self.assertGreaterEqual(high_pbo["pbo"], 0.5)

    def test_metrics_sortino_calmar_dd_pf_expectancy(self) -> None:
        returns = [0.02, -0.01, 0.03, -0.005, 0.015, 0.025, -0.015, 0.01]
        m = edgelab.compute_metrics(returns, kind="returns", periods_per_year=252)
        self.assertGreater(m["sortino_ratio"], 0.0)
        self.assertGreater(m["calmar_ratio"], 0.0)
        self.assertGreater(m["max_drawdown_pct"], 0.0)
        self.assertGreater(m["profit_factor"], 1.0)
        self.assertAlmostEqual(m["expectancy"], sum(returns) / len(returns), places=6)

    def test_cli_cpcv_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mat_path = Path(tmp) / "matrix.json"
            mat_path.write_text(
                json.dumps([
                    [0.01, 0.02, -0.005, 0.015, 0.01, 0.02, -0.004, 0.012],
                    [-0.01, -0.005, 0.002, -0.01, -0.008, -0.004, 0.001, -0.009],
                ]),
                encoding="utf-8",
            )
            cpcv_proc = subprocess.run(
                [sys.executable, str(ROOT / "edgelab.py"), "cpcv", "--n-splits", "4", "--n-test-splits", "2", "--returns-matrix", str(mat_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cpcv_proc.returncode, 0)
            cpcv_out = json.loads(cpcv_proc.stdout)
            self.assertEqual(cpcv_out["n_folds"], 6)
            self.assertIn("pbo_analysis", cpcv_out)

            trades_path = Path(tmp) / "trades.json"
            trades_path.write_text(json.dumps({"trades": [{"pnl": 100}, {"pnl": -40}, {"pnl": 80}, {"pnl": -20}]}), encoding="utf-8")
            m_proc = subprocess.run(
                [sys.executable, str(ROOT / "edgelab.py"), "metrics", "--input", str(trades_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(m_proc.returncode, 0)
            m_out = json.loads(m_proc.stdout)
            self.assertEqual(m_out["kind"], "trades")
            self.assertAlmostEqual(m_out["profit_factor"], 3.0, places=6)
            self.assertAlmostEqual(m_out["expectancy"], 30.0, places=6)

    def test_ohlc_audit_mc_perm_and_3state_risk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bars_path = Path(tmp) / "bars.json"
            bars_path.write_text(json.dumps([
                {"ts": 0, "open": 1.1, "high": 1.2, "low": 1.0, "close": 1.15},
                {"ts": 0, "open": 1.15, "high": 1.10, "low": 1.05, "close": 1.12},
            ]), encoding="utf-8")
            res_ohlc = edgelab.audit_ohlc_bars(str(bars_path))
            self.assertFalse(res_ohlc["ok"])
            self.assertEqual(len(res_ohlc["violations"]), 2)

            ks_path = Path(tmp) / "ks.json"
            ks_path.write_text(json.dumps({"trading_state": "reducing", "current_drawdown_pct": 1.5}), encoding="utf-8")
            res_ks = edgelab.simulate_risk(state_path=str(ks_path))
            self.assertFalse(res_ks["safe_to_trade"])
            self.assertTrue(res_ks["reduce_only_allowed"])

            mc_win = edgelab.run_mc_permutation([0.02, 0.015, 0.018, 0.022, 0.019, 0.021, 0.017], n_perms=200, seed=42)
            self.assertTrue(mc_win["passed"])
            self.assertLessEqual(mc_win["p_value"], 0.05)

    def test_studio_installer_check_json(self) -> None:
        install_py = Path(__file__).resolve().parents[1] / "setup" / "install.py"
        proc = subprocess.run([sys.executable, str(install_py), "--check", "--json"], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["studio"], "EdgeLab")
        self.assertIn("core", payload["profiles"])


if __name__ == "__main__":
    unittest.main()
