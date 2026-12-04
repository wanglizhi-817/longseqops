from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import platform
import random
import statistics
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from .analysis import analyze_replays
from .io import write_json


DATASETS = {
    "movielens-100k": {
        "url": "https://files.grouplens.org/datasets/movielens/ml-100k.zip",
        "directory": "ml-100k",
        "ratings": "u.data",
        "separator": "\t",
        "sha256": "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229",
    },
    "movielens-1m": {
        "url": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
        "directory": "ml-1m",
        "ratings": "ratings.dat",
        "separator": "::",
        "sha256": "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20",
    },
}

REPLAY_FIELDS = [
    "request_id", "user_id", "cohort", "label", "variant_id", "score",
    "history_events", "history_bytes", "device_ms", "state_age_ms",
    "feature_timestamp_ms", "request_timestamp_ms", "dataset", "model",
    "hardware_profile", "cost_metric",
]


@dataclass(frozen=True)
class Event:
    item: str
    timestamp: int


def _safe_extract(archive: Path, target: Path) -> None:
    root = target.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            destination = (target / member.filename).resolve()
            if destination != root and root not in destination.parents:
                raise ValueError(f"unsafe archive member: {member.filename}")
        bundle.extractall(target)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def acquire_dataset(name: str, cache_dir: str | Path) -> Path:
    if name not in DATASETS:
        raise ValueError(f"unsupported dataset: {name}")
    spec = DATASETS[name]
    cache = Path(cache_dir).expanduser()
    dataset_root = cache / str(spec["directory"])
    ratings = dataset_root / str(spec["ratings"])
    if ratings.exists():
        return dataset_root
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / f"{spec['directory']}.zip"
    request = urllib.request.Request(str(spec["url"]), headers={"User-Agent": "LongSeqOps/0.3"})
    with urllib.request.urlopen(request, timeout=60) as response, archive.open("wb") as stream:
        while chunk := response.read(1024 * 1024):
            stream.write(chunk)
    observed = _sha256(archive)
    if observed != spec["sha256"]:
        raise ValueError(f"dataset checksum mismatch: expected {spec['sha256']}, got {observed}")
    _safe_extract(archive, cache)
    if not ratings.exists():
        raise ValueError(f"dataset archive did not contain {ratings.name}")
    return dataset_root


def load_movielens(name: str, dataset_root: str | Path, min_rating: float = 4.0) -> dict[str, list[Event]]:
    if name not in DATASETS:
        raise ValueError(f"unsupported dataset: {name}")
    spec = DATASETS[name]
    path = Path(dataset_root) / str(spec["ratings"])
    if not path.exists():
        raise FileNotFoundError(path)
    histories: dict[str, list[Event]] = defaultdict(list)
    with path.open(encoding="latin-1") as stream:
        for line_number, raw in enumerate(stream, 1):
            parts = raw.rstrip("\n").split(str(spec["separator"]))
            if len(parts) != 4:
                raise ValueError(f"malformed rating at line {line_number}")
            user, item, rating, timestamp = parts
            if float(rating) >= min_rating:
                histories[user].append(Event(item=item, timestamp=int(timestamp)))
    for events in histories.values():
        events.sort(key=lambda event: (event.timestamp, event.item))
    return dict(histories)


def parse_strategies(value: str) -> list[tuple[str, int | None]]:
    output: list[tuple[str, int | None]] = []
    seen = set()
    for token in value.split(","):
        token = token.strip().lower().replace("-", "_")
        if not token or token in seen:
            continue
        if token == "full":
            output.append(("full", None))
        elif token.startswith("last_") and token[5:].isdigit() and int(token[5:]) > 0:
            output.append((token, int(token[5:])))
        else:
            raise ValueError(f"invalid strategy: {token}")
        seen.add(token)
    if not output or output[0][0] != "full":
        raise ValueError("strategies must start with full")
    return output


class MarkovModel:
    name = "markov"

    def __init__(self, sequences: Iterable[Sequence[Event]]):
        self.transitions: dict[str, Counter[str]] = defaultdict(Counter)
        self.totals: Counter[str] = Counter()
        for sequence in sequences:
            for left, right in zip(sequence, sequence[1:]):
                self.transitions[left.item][right.item] += 1
                self.totals[left.item] += 1

    def score(self, history: Sequence[Event], candidate: str) -> float:
        if not history:
            return 0.0
        source = history[-1].item
        return self.transitions[source][candidate] / max(1, self.totals[source])


class ItemKNNModel:
    name = "item-knn"

    def __init__(self, sequences: Iterable[Sequence[Event]], window: int = 10):
        self.cooccurrence: dict[str, Counter[str]] = defaultdict(Counter)
        self.frequency: Counter[str] = Counter()
        for sequence in sequences:
            items = [event.item for event in sequence]
            self.frequency.update(set(items))
            for index, item in enumerate(items):
                for other in items[index + 1:index + 1 + window]:
                    if item != other:
                        self.cooccurrence[item][other] += 1
                        self.cooccurrence[other][item] += 1

    def score(self, history: Sequence[Event], candidate: str) -> float:
        value = 0.0
        for event in history:
            numerator = self.cooccurrence[event.item][candidate]
            denominator = math.sqrt(max(1, self.frequency[event.item]) * max(1, self.frequency[candidate]))
            value += numerator / denominator
        return value / math.sqrt(max(1, len(history)))


def _cohort(length: int) -> str:
    if length < 50:
        return "history_20_49"
    if length < 200:
        return "history_50_199"
    return "history_200_plus"


def _calibrate(raw_scores: Sequence[float]) -> list[float]:
    center = statistics.mean(raw_scores)
    spread = statistics.pstdev(raw_scores)
    if spread <= 1e-12:
        return [0.5 for _ in raw_scores]
    output = []
    for value in raw_scores:
        z = max(-12.0, min(12.0, (value - center) / spread))
        output.append(1.0 / (1.0 + math.exp(-z)))
    return output


def _profile(scorer: Callable[[], list[float]], repeats: int) -> tuple[list[float], float]:
    timings = []
    scores: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        scores = scorer()
        timings.append((time.perf_counter_ns() - start) / 1_000_000)
    return scores, statistics.median(timings)


def _ranking_metrics(ranks: Sequence[int], cutoff: int) -> dict[str, float]:
    return {
        f"recall@{cutoff}": statistics.mean(float(rank <= cutoff) for rank in ranks),
        f"ndcg@{cutoff}": statistics.mean(1.0 / math.log2(rank + 1) if rank <= cutoff else 0.0 for rank in ranks),
        f"mrr@{cutoff}": statistics.mean(1.0 / rank if rank <= cutoff else 0.0 for rank in ranks),
        "mean_rank": statistics.mean(ranks),
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REPLAY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _write_benchmark_html(path: Path, result: Mapping[str, object]) -> None:
    metrics = result["ranking"]
    strategies = list(metrics)
    max_cost = max(float(metrics[name]["median_compute_ms"]) for name in strategies) or 1.0
    max_ndcg = max(float(metrics[name]["ndcg@10"]) for name in strategies) or 1.0
    colors = ["#0f766e", "#2563eb", "#d97706", "#9333ea", "#dc2626"]
    points = []
    legend = []
    for index, name in enumerate(strategies):
        cost = float(metrics[name]["median_compute_ms"])
        ndcg = float(metrics[name]["ndcg@10"])
        x = 70 + 680 * cost / max_cost
        y = 330 - 250 * ndcg / max_ndcg
        color = colors[index % len(colors)]
        points.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='8' fill='{color}'/><text x='{x + 12:.1f}' y='{y + 5:.1f}'>{html.escape(name)}</text>")
        legend.append(
            f"<tr><td>{html.escape(name)}</td><td>{int(metrics[name]['history_events'])}</td>"
            f"<td>{metrics[name]['recall@10']:.4f}</td><td>{ndcg:.4f}</td>"
            f"<td>{cost:.4f}</td></tr>"
        )
    dataset = html.escape(str(result["dataset"]))
    model = html.escape(str(result["model"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"""<!doctype html><html><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>LongSeqOps public benchmark</title><style>body{{font:16px system-ui;max-width:1120px;margin:40px auto;padding:0 18px;color:#152238}}h1{{font-size:40px;margin-bottom:6px}}.sub{{font-size:19px;color:#526176}}.grid{{display:grid;grid-template-columns:1.3fr 1fr;gap:28px;align-items:start}}.card{{border:1px solid #dce3eb;border-radius:16px;padding:20px;background:#fff}}table{{border-collapse:collapse;width:100%}}th,td{{padding:10px;border-bottom:1px solid #e7edf3;text-align:right}}th:first-child,td:first-child{{text-align:left}}.note{{background:#ecfdf5;border-left:4px solid #0f766e;padding:14px;margin-top:24px}}svg text{{font:13px system-ui;fill:#334155}}@media(max-width:800px){{.grid{{grid-template-columns:1fr}}}}</style><h1>LongSeqOps public benchmark</h1><p class='sub'>{dataset} · {model} · leave-last-one-out · {result['users']} users</p><div class='grid'><div class='card'><svg viewBox='0 0 820 380' width='100%' role='img' aria-label='NDCG versus measured compute'><line x1='70' y1='330' x2='770' y2='330' stroke='#94a3b8'/><line x1='70' y1='330' x2='70' y2='60' stroke='#94a3b8'/><text x='360' y='370'>Measured device time (ms, lower is better)</text><text transform='translate(18 245) rotate(-90)'>NDCG@10 (higher is better)</text>{''.join(points)}</svg></div><div class='card'><table><tr><th>Policy</th><th>Events</th><th>Recall@10</th><th>NDCG@10</th><th>ms</th></tr>{''.join(legend)}</table></div></div><p class='note'>This is a reproducible public smoke benchmark. It validates the benchmark harness and value-cost workflow; it is not evidence of enterprise GPU savings or ultra-long-history behavior.</p></html>""", encoding="utf-8")


def run_public_benchmark(
    *, dataset: str, model_name: str, strategies: str, out_dir: str | Path,
    cache_dir: str | Path = "~/.cache/longseqops", dataset_root: str | Path | None = None,
    max_users: int = 500, negatives: int = 99, min_history: int = 20,
    min_rating: float = 4.0, seed: int = 17, profile_repeats: int = 5,
    bootstrap_iterations: int = 200,
) -> dict[str, object]:
    if max_users <= 0 or negatives <= 0 or min_history < 2 or profile_repeats <= 0:
        raise ValueError("max_users, negatives, profile_repeats must be positive and min_history must be >= 2")
    declared = parse_strategies(strategies)
    root = Path(dataset_root) if dataset_root else acquire_dataset(dataset, cache_dir)
    histories = load_movielens(dataset, root, min_rating=min_rating)
    eligible = [(user, events) for user, events in histories.items() if len(events) >= min_history + 1]
    eligible.sort(key=lambda pair: pair[0])
    rng = random.Random(seed)
    if len(eligible) > max_users:
        eligible = sorted(rng.sample(eligible, max_users), key=lambda pair: pair[0])
    if not eligible:
        raise ValueError("no users satisfy the minimum-history requirement")
    train_sequences = [events[:-1] for _, events in eligible]
    if model_name == "markov":
        model = MarkovModel(train_sequences)
    elif model_name == "item-knn":
        model = ItemKNNModel(train_sequences)
    else:
        raise ValueError(f"unsupported model: {model_name}")
    universe = sorted({event.item for events in histories.values() for event in events})
    if len(universe) <= negatives + 1:
        raise ValueError("item universe is too small for requested negatives")

    rows: list[dict[str, object]] = []
    ranks: dict[str, list[float]] = defaultdict(list)
    cost_samples: dict[str, list[float]] = defaultdict(list)
    history_samples: dict[str, list[int]] = defaultdict(list)
    for user, events in eligible:
        train, positive = events[:-1], events[-1]
        seen = {event.item for event in events}
        pool = [item for item in universe if item not in seen]
        if len(pool) < negatives:
            continue
        candidates = [positive.item] + rng.sample(pool, negatives)
        full_result: tuple[list[float], list[float], float, int] | None = None
        for variant, cap in declared:
            history = train if cap is None else train[-cap:]
            raw, elapsed_ms = _profile(
                lambda h=history: [model.score(h, candidate) for candidate in candidates],
                profile_repeats,
            )
            probabilities = _calibrate(raw)
            greater = sum(score > raw[0] for score in raw[1:])
            tied = sum(score == raw[0] for score in raw[1:])
            rank = 1.0 + greater + 0.5 * tied
            ranks[variant].append(rank)
            cost_samples[variant].append(elapsed_ms)
            history_samples[variant].append(len(history))
            if variant == "full":
                full_result = (raw, probabilities, elapsed_ms, len(history))
            for index, candidate in enumerate(candidates):
                rows.append({
                    "request_id": f"{user}:{positive.timestamp}:{candidate}", "user_id": user,
                    "cohort": _cohort(len(train)), "label": int(index == 0), "variant_id": variant,
                    "score": probabilities[index], "history_events": len(history),
                    "history_bytes": len(history) * 16, "device_ms": elapsed_ms,
                    "state_age_ms": 0, "feature_timestamp_ms": train[-1].timestamp * 1000,
                    "request_timestamp_ms": positive.timestamp * 1000, "dataset": dataset,
                    "model": model_name, "hardware_profile": "python-stdlib-wall-clock",
                    "cost_metric": "device_wall_clock_ms",
                })
        if full_result is None:
            raise AssertionError("full strategy was not evaluated")
        _, probabilities, elapsed_ms, history_length = full_result
        for index, candidate in enumerate(candidates):
            rows.append({
                "request_id": f"{user}:{positive.timestamp}:{candidate}", "user_id": user,
                "cohort": _cohort(len(train)), "label": int(index == 0), "variant_id": "noop",
                "score": probabilities[index], "history_events": history_length,
                "history_bytes": history_length * 16, "device_ms": elapsed_ms,
                "state_age_ms": 0, "feature_timestamp_ms": train[-1].timestamp * 1000,
                "request_timestamp_ms": positive.timestamp * 1000, "dataset": dataset,
                "model": model_name, "hardware_profile": "python-stdlib-wall-clock",
                "cost_metric": "device_wall_clock_ms",
            })

    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    replay_path = output / "replays.csv"
    _write_csv(replay_path, rows)
    analysis = analyze_replays(rows, REPLAY_FIELDS, reference="full", noop="noop", bootstrap_iterations=bootstrap_iterations)
    write_json(output / "analysis.json", analysis)
    ranking = {}
    for variant, _ in declared:
        summary = _ranking_metrics(ranks[variant], cutoff=10)
        summary.update({
            "users": len(ranks[variant]),
            "history_events": round(statistics.mean(history_samples[variant]), 3),
            "median_compute_ms": round(statistics.median(cost_samples[variant]), 6),
            "p95_compute_ms": round(sorted(cost_samples[variant])[max(0, math.ceil(0.95 * len(cost_samples[variant])) - 1)], 6),
        })
        ranking[variant] = summary
    result: dict[str, object] = {
        "schema_version": "1.0", "benchmark_scope": "public-smoke",
        "dataset": dataset, "dataset_source": DATASETS[dataset]["url"], "model": model_name,
        "users": len({row["user_id"] for row in rows}), "candidates_per_user": negatives + 1,
        "split": "leave-last-one-out", "min_rating": min_rating, "min_history": min_history,
        "seed": seed, "cost_metric": "median Python device wall-clock ms; not portable across machines",
        "runtime": {
            "platform": platform.platform(), "machine": platform.machine(),
            "python": platform.python_version(), "profile_repeats": profile_repeats,
        },
        "ranking": ranking, "artifacts": {
            "replays": str(replay_path), "analysis": str(output / "analysis.json"),
            "report": str(output / "report.html"),
        },
        "claim_boundary": "Harness smoke benchmark only; no enterprise, GPU-saving, or ultra-long-history claim.",
    }
    write_json(output / "benchmark.json", result)
    _write_benchmark_html(output / "report.html", result)
    return result
