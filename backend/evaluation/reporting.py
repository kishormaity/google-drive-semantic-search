import csv
import json
import os
from typing import Dict, List


def write_evaluation_artifacts(
    output_dir: str,
    config: Dict,
    index_stats: Dict,
    summary: Dict,
    per_query_results: List[Dict],
    category_metrics: Dict[str, Dict],
    failures: List[Dict],
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "configuration.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    with open(os.path.join(output_dir, "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"index_stats": index_stats, "experiment_name": config.get("experiment_name")}, f, indent=2)

    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(output_dir, "per_query_results.jsonl"), "w", encoding="utf-8") as f:
        for row in per_query_results:
            f.write(json.dumps(row) + "\n")

    with open(os.path.join(output_dir, "failure_analysis.jsonl"), "w", encoding="utf-8") as f:
        for row in failures:
            f.write(json.dumps(row) + "\n")

    with open(os.path.join(output_dir, "category_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "query_count", "recall@5", "mrr", "ndcg@5", "mean_latency_ms"])
        for cat, vals in sorted(category_metrics.items()):
            writer.writerow([
                cat,
                vals["query_count"],
                vals["recall@5"],
                vals["mrr"],
                vals["ndcg@5"],
                vals["mean_latency_ms"],
            ])

    with open(os.path.join(output_dir, "retrieval_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "k=1", "k=3", "k=5", "k=10"])
        for metric_name in ["precision", "recall", "hit_rate", "ndcg"]:
            row = [metric_name] + [summary["overall_metrics"].get(f"{metric_name}@{k}", "") for k in [1, 3, 5, 10]]
            writer.writerow(row)

    md_lines = [
        f"# Baseline Evaluation Results: {config.get('experiment_name')}",
        "",
        "## Overall Retrieval Metrics (Answerable Queries)",
        "",
        "| Metric | K=1 | K=3 | K=5 | K=10 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for m in ["precision", "recall", "hit_rate", "ndcg"]:
        vals = [str(summary["overall_metrics"].get(f"{m}@{k}", "N/A")) for k in [1, 3, 5, 10]]
        md_lines.append(f"| {m.upper()} | " + " | ".join(vals) + " |")
    md_lines.append(f"\n- **MRR**: {summary['overall_metrics'].get('mrr')}")
    md_lines.append(f"- **Mean Latency (ms)**: {summary['latency_stats'].get('mean_ms')}")
    md_lines.append(f"- **P95 Latency (ms)**: {summary['latency_stats'].get('p95_ms')}")

    with open(os.path.join(output_dir, "BASELINE_RESULTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
