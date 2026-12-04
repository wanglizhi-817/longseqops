import csv
import json
import tempfile
import unittest
from pathlib import Path

from longseqops.analysis import analyze_replays
from longseqops.benchmark import _sha256, load_movielens, parse_strategies, run_public_benchmark
from longseqops.bootstrap import clustered_mean_ci
from longseqops.optimizer import optimize_policy
from longseqops.schema import REQUIRED, validate_replays
from longseqops.tmall import import_tmall_replays


def replay_rows(requests=40):
    rows = []
    configs = {
        "full": (2000, 2_400_000, 8.0),
        "noop": (2000, 2_400_000, 8.0),
        "last_100": (100, 150_000, 3.0),
        "last_20": (20, 32_000, 1.0),
    }
    for index in range(requests):
        label = float(index % 3 == 0)
        cohort = "power" if index % 2 == 0 else "casual"
        base = 0.82 if label else 0.18
        for variant, (events, size, gpu_ms) in configs.items():
            if variant in {"full", "noop"}:
                score = base
            elif variant == "last_100":
                gap = 0.08 if cohort == "power" else 0.03
                score = base - gap if label else base + gap
            else:
                gap = 0.20 if cohort == "power" else 0.10
                score = base - gap if label else base + gap
            rows.append({
                "request_id": f"r{index:04d}", "user_id": f"u{index % 10:03d}", "cohort": cohort,
                "label": label, "variant_id": variant, "score": score,
                "history_events": events, "history_bytes": size, "gpu_ms": gpu_ms,
                "state_age_ms": (index % 4) * 120_000,
                "feature_timestamp_ms": 1_700_000_000_000 + index,
                "request_timestamp_ms": 1_700_000_001_000 + index,
            })
    return rows


class LongSeqOpsTests(unittest.TestCase):
    def setUp(self):
        self.rows = replay_rows()
        self.columns = sorted(REQUIRED)

    def test_schema_and_noop_invariant(self):
        result = validate_replays(self.rows, self.columns)
        self.assertTrue(result["valid"])
        broken = [dict(row) for row in self.rows]
        next(row for row in broken if row["variant_id"] == "noop")["score"] += 0.01
        result = validate_replays(broken, self.columns)
        self.assertFalse(result["valid"])
        self.assertIn("noop_score_mismatch", {issue["code"] for issue in result["issues"]})

    def test_future_feature_leakage_is_hard_error(self):
        broken = [dict(row) for row in self.rows]
        broken[0]["feature_timestamp_ms"] = broken[0]["request_timestamp_ms"] + 1
        result = validate_replays(broken, self.columns)
        self.assertFalse(result["valid"])

    def test_noop_must_keep_history_contract(self):
        broken = [dict(row) for row in self.rows]
        next(row for row in broken if row["variant_id"] == "noop")["history_events"] -= 1
        result = validate_replays(broken, self.columns)
        self.assertFalse(result["valid"])
        self.assertIn("noop_history_contract_mismatch", {issue["code"] for issue in result["issues"]})

    def test_analysis_is_paired_and_cluster_bootstrapped(self):
        result = analyze_replays(self.rows, self.columns, bootstrap_iterations=100)
        variants = {row["variant_id"]: row for row in result["variants"]}
        self.assertAlmostEqual(variants["full"]["loss_increase_vs_reference"]["mean"], 0.0)
        self.assertEqual(variants["last_100"]["loss_increase_vs_reference"]["clusters"], 10)
        self.assertGreater(variants["last_20"]["mean_logloss"], variants["last_100"]["mean_logloss"])
        self.assertIn("last_100", result["frontier"])
        self.assertNotIn("noop", result["frontier"])
        self.assertTrue(all("variants" in bucket and "frontier" in bucket for bucket in result["state_staleness"]))

    def test_analysis_requires_real_bootstrap(self):
        with self.assertRaises(ValueError):
            analyze_replays(self.rows, self.columns, bootstrap_iterations=0)

    def test_optimizer_respects_budget_and_cohort_gate(self):
        analysis = analyze_replays(self.rows, self.columns, bootstrap_iterations=20)
        plan = optimize_policy(analysis, gpu_ms_budget=3.0, max_cohort_loss_increase=0.2)
        self.assertTrue(plan["feasible"])
        self.assertLessEqual(plan["estimated_weighted_gpu_ms"], 3.0)
        self.assertEqual({row["cohort"] for row in plan["selection"]}, {"power", "casual"})
        self.assertNotIn("noop", {row["variant_id"] for row in plan["selection"]})

    def test_sparse_variant_coverage_is_rejected(self):
        broken = self.rows[:-1]
        result = validate_replays(broken, self.columns)
        self.assertFalse(result["valid"])
        self.assertIn("nonuniform_variant_coverage", {issue["code"] for issue in result["issues"]})

    def test_noop_is_required_for_every_request(self):
        broken = [row for row in self.rows if row["variant_id"] != "noop"]
        result = validate_replays(broken, self.columns)
        self.assertFalse(result["valid"])
        self.assertIn("missing_noop", {issue["code"] for issue in result["issues"]})

    def test_empty_and_malformed_exports_are_rejected(self):
        self.assertFalse(validate_replays([], self.columns)["valid"])
        broken = [dict(row) for row in self.rows]
        broken[0]["gpu_ms"] = "NaN"
        broken[1]["cohort"] = ""
        result = validate_replays(broken, self.columns)
        codes = {issue["code"] for issue in result["issues"]}
        self.assertIn("invalid_or_nonfinite_numeric", codes)
        self.assertIn("empty_identifier", codes)

    def test_reference_and_noop_must_be_distinct(self):
        result = validate_replays(self.rows, self.columns, reference="full", noop="full")
        self.assertFalse(result["valid"])
        self.assertEqual(result["issues"][0]["code"], "reference_equals_noop")

    def test_optimizer_uses_ci_upper_bound_not_only_mean(self):
        analysis = analyze_replays(self.rows, self.columns, bootstrap_iterations=20)
        for cohort in analysis["cohorts"]:
            for variant in cohort["variants"]:
                if variant["variant_id"] != "full":
                    variant["loss_increase_vs_reference"]["high"] = 1.0
        plan = optimize_policy(analysis, gpu_ms_budget=7.0, max_cohort_loss_increase=0.2)
        self.assertFalse(plan["feasible"])
        self.assertEqual(plan["infeasible_reason"], "gpu_budget_below_minimum")
        self.assertTrue(all(row["reason"] == "cohort_quality_ci_high_gate" for row in plan["rejected"]))

    def test_optimizer_reports_minimum_when_budget_is_infeasible(self):
        analysis = analyze_replays(self.rows, self.columns, bootstrap_iterations=20)
        plan = optimize_policy(analysis, gpu_ms_budget=0.1, max_cohort_loss_increase=1.0)
        self.assertFalse(plan["feasible"])
        self.assertEqual(plan["infeasible_reason"], "gpu_budget_below_minimum")
        self.assertGreater(plan["minimum_feasible_gpu_ms"], plan["gpu_ms_budget"])

    def test_optimizer_rejects_invalid_cost_inputs(self):
        analysis = analyze_replays(self.rows, self.columns, bootstrap_iterations=20)
        with self.assertRaises(ValueError):
            optimize_policy(analysis, gpu_ms_budget=-1.0)
        with self.assertRaises(ValueError):
            optimize_policy(analysis, gpu_ms_budget=1.0, cost_resolution_ms=0.0)

    def test_tmall_import_joins_real_labels_and_requires_profile_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train_format1.csv"
            predictions = root / "predictions.csv"
            registry = root / "registry.json"
            output = root / "replays.csv"
            with train.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["user_id", "merchant_id", "label"])
                writer.writeheader()
                writer.writerow({"user_id": "7", "merchant_id": "13", "label": "1"})
            fields = [
                "user_id", "merchant_id", "variant_id", "score", "history_events", "history_bytes",
                "gpu_ms", "state_age_ms", "feature_timestamp_ms", "request_timestamp_ms",
                "model_version", "policy_version", "hardware_profile",
            ]
            rows = []
            for variant, score, events, size, gpu in (
                ("full", "0.8", "240", "48000", "4.2"),
                ("noop", "0.8", "240", "48000", "4.3"),
                ("last_50", "0.76", "50", "10000", "1.4"),
            ):
                rows.append({
                    "user_id": "7", "merchant_id": "13", "variant_id": variant, "score": score,
                    "history_events": events, "history_bytes": size, "gpu_ms": gpu, "state_age_ms": "0",
                    "feature_timestamp_ms": "1700000000000", "request_timestamp_ms": "1700000001000",
                    "model_version": "ranker-42", "policy_version": "tmall-registry-1",
                    "hardware_profile": "a10-batch-256-fp16",
                })
            with predictions.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            registry.write_text(json.dumps({"variants": {name: {} for name in ("full", "noop", "last_50")}}))
            result = import_tmall_replays(train, predictions, output, registry_path=registry)
            self.assertEqual(result["requests"], 1)
            self.assertIn("model training", result["capability_scope"])
            self.assertTrue(result["validation"]["valid"])
            with output.open(newline="", encoding="utf-8") as stream:
                imported = list(csv.DictReader(stream))
            self.assertEqual({row["cohort"] for row in imported}, {"history_200_999"})
            self.assertEqual({row["dataset"] for row in imported}, {"Tianchi Tmall Repeat Buyer Prediction"})

            rows[-1]["hardware_profile"] = "cpu-test"
            with predictions.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, "cannot mix"):
                import_tmall_replays(train, predictions, output, registry_path=registry)

    def test_cluster_bootstrap_is_deterministic(self):
        values = [(f"u{i % 4}", float(i)) for i in range(20)]
        self.assertEqual(clustered_mean_ci(values, iterations=50, seed=3), clustered_mean_ci(values, iterations=50, seed=3))

    def test_public_benchmark_runs_on_real_format_fixture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "ml-100k"
            dataset.mkdir()
            lines = []
            timestamp = 1_700_000_000
            for user in range(1, 7):
                for offset in range(10):
                    item = ((user * 3 + offset) % 30) + 1
                    lines.append(f"{user}\t{item}\t5\t{timestamp}\n")
                    timestamp += 1
            (dataset / "u.data").write_text("".join(lines), encoding="latin-1")
            loaded = load_movielens("movielens-100k", dataset)
            self.assertEqual(len(loaded), 6)
            self.assertEqual(parse_strategies("full,last-2"), [("full", None), ("last_2", 2)])
            output = root / "output"
            result = run_public_benchmark(
                dataset="movielens-100k", model_name="item-knn", strategies="full,last-2",
                out_dir=output, dataset_root=dataset, max_users=5, negatives=5,
                min_history=5, profile_repeats=1, bootstrap_iterations=10, seed=2,
            )
            self.assertEqual(result["benchmark_scope"], "public-smoke")
            self.assertEqual(set(result["ranking"]), {"full", "last_2"})
            self.assertTrue((output / "replays.csv").exists())
            self.assertTrue((output / "analysis.json").exists())
            self.assertIn("public smoke benchmark", (output / "report.html").read_text())
            analysis = json.loads((output / "analysis.json").read_text())
            self.assertEqual(analysis["validation"]["cost_field"], "device_ms")
            self.assertTrue(all("mean_device_ms" in row and "mean_gpu_ms" not in row for row in analysis["variants"]))

    def test_public_benchmark_rejects_invalid_strategy(self):
        with self.assertRaisesRegex(ValueError, "start with full"):
            parse_strategies("last-20,full")

    def test_dataset_checksum_is_stable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "payload"
            path.write_bytes(b"longseqops")
            self.assertEqual(_sha256(path), "a72bf7fd32842c4f6c034691be3e1802f24da8d5316d24fb89c4dcdf505412ab")


if __name__ == "__main__":
    unittest.main()
