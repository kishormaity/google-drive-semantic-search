import os
from evaluation.runner import run_evaluation


def test_evaluation_runner_smoke_test(tmp_path):
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg_path = os.path.join(backend_dir, "evaluation", "configs", "baseline.json")
    out_dir = str(tmp_path / "eval_out")
    idx_dir = str(tmp_path / "eval_idx")

    summary = run_evaluation(
        config_path=cfg_path,
        split="test",
        output_dir=out_dir,
        index_dir=idx_dir,
        rebuild_index=True,
        smoke_test=True,
    )
    assert summary["total_queries"] == 17
    assert os.path.exists(os.path.join(out_dir, "summary.json"))
    assert os.path.exists(os.path.join(out_dir, "per_query_results.jsonl"))
    assert os.path.exists(os.path.join(out_dir, "BASELINE_RESULTS.md"))
