from __future__ import annotations

import html
from pathlib import Path
from typing import Mapping


def write_html(path: str | Path, analysis: Mapping[str, object]) -> Path:
    rows = "".join(
        f"<tr><td>{html.escape(str(row['variant_id']))}</td><td>{row['mean_history_events']:.1f}</td>"
        f"<td>{row['mean_cost_ms']:.3f}</td><td>{row['p95_cost_ms']:.3f}</td><td>{row['mean_logloss']:.6f}</td>"
        f"<td>{row['loss_increase_vs_reference']['mean']:+.6f}</td></tr>" for row in analysis["variants"]
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    cost_label = "GPU ms" if analysis["validation"].get("cost_field") == "gpu_ms" else "Device ms"
    target.write_text(f"""<!doctype html><meta charset='utf-8'><title>LongSeqOps evidence report</title><style>body{{font:16px system-ui;max-width:1100px;margin:42px auto;color:#172033}}h1{{font-size:36px}}.tag{{color:#0f766e}}table{{border-collapse:collapse;width:100%;margin:24px 0}}th,td{{padding:11px;border-bottom:1px solid #dbe3ea;text-align:right}}th:first-child,td:first-child{{text-align:left}}.note{{padding:16px;background:#ecfdf5;border-left:4px solid #10b981}}</style><h1>LongSeqOps evidence report</h1><p class='tag'>Pay for history only when history pays back.</p><p>{analysis['validation']['requests']} requests · {analysis['validation']['users']} users · reference: {analysis['reference_variant']}</p><table><tr><th>Variant</th><th>Events</th><th>Mean {cost_label}</th><th>P95 {cost_label}</th><th>Logloss</th><th>Δ loss vs full</th></tr>{rows}</table><p><b>Non-dominated frontier:</b> {', '.join(analysis['frontier'])}</p><p class='note'>User-cluster bootstrap preserves repeated requests from the same user. This is frozen-model replay evidence, not an online causal claim.</p>""", encoding="utf-8")
    return target
