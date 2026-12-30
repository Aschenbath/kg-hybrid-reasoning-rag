"""
Reproducible Experiment & Ablation Runner for AgriAI-Reasoner.

Executes:
  1. Knowledge Graph dataset generation & integrity validation.
  2. Genetic Algorithm (GA) hyperparameter optimization strictly on validation split (30 queries).
  3. Held-out Test Set (50 queries) & Full Benchmark (80 queries) ablation across 6 variants.
  4. Few-shot distribution calibration sensitivity sweep across noise severity levels.
  5. Persists all raw metrics to experiments/results.json for paper tables, charts, and web UI.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.kg_builder import save_dataset
from core.embeddings import SemanticEmbeddingEngine
from core.ga_optimizer import evaluate_query_set
from core.pipeline import AgriAIReasoner


def main() -> None:
    data_dir = os.path.join(ROOT, "data")
    exp_dir = os.path.join(ROOT, "experiments")
    os.makedirs(exp_dir, exist_ok=True)

    print("[1/4] Building & validating AgriAI-KG dataset...")
    ds_stats = save_dataset(data_dir)
    print("Dataset stats:", json.dumps(ds_stats, ensure_ascii=False))

    reasoner = AgriAIReasoner(data_dir, tail_noise_std=0.58)
    cal_summary = reasoner.emb_engine.calibrate(lambda_cal=reasoner.default_params.lambda_cal)
    print("Initial Few-Shot Calibration summary:", cal_summary)

    print("[2/4] Running Genetic Algorithm (GA) weight optimization on Validation Split (30 queries)...")
    t_ga = time.perf_counter()
    ga_out = reasoner.run_ga_optimization(pop_size=16, generations=20)
    ga_time_s = round(time.perf_counter() - t_ga, 2)
    ga_out["elapsed_seconds"] = ga_time_s
    print(f"GA finished in {ga_time_s}s | Best Val Fitness = {ga_out['best_fitness']} | Params = {ga_out['best_params']}")

    print("[3/4] Running 6-variant Ablation Study on Held-Out Test Split (50 queries) and Full Benchmark (80 queries)...")
    test_bench = reasoner.run_benchmark(split="test")
    all_bench = reasoner.run_benchmark(split="all")

    print("\n=== HELD-OUT TEST SET (50 queries) ===")
    for m in test_bench["methods"]:
        print(
            f"  {m['model']:<24} | Hits@1={m['hits_at_1']:5.1f}% | Hits@3={m['hits_at_3']:5.1f}% | "
            f"PathF1={m['path_f1']:5.1f}% | Tail@1={m['tail_hits_at_1']:5.1f}% | "
            f"Halluc={m['hallucination_rate']:5.1f}% | AbstF1={m['abstention_f1']:5.1f}% | Lat={m['avg_latency_ms']:5.2f}ms"
        )

    print("\n[4/4] Running Few-Shot Noise / Calibration Sensitivity Sweep...")
    test_queries = [q for q in reasoner.queries if q["split"] == "test"]
    sensitivity = []
    for noise_std in [0.20, 0.35, 0.50, 0.65, 0.80]:
        r_tmp = AgriAIReasoner(data_dir, tail_noise_std=noise_std)
        cal_stat = r_tmp.emb_engine.calibrate(lambda_cal=reasoner.ga_params.lambda_cal)
        m_no_cal = evaluate_query_set(
            test_queries, r_tmp.kg_engine, r_tmp.emb_engine, r_tmp.verifier,
            "hybrid", reasoner.ga_params, use_calibration=False, use_contrastive=True
        )
        m_with_cal = evaluate_query_set(
            test_queries, r_tmp.kg_engine, r_tmp.emb_engine, r_tmp.verifier,
            "hybrid", reasoner.ga_params, use_calibration=True, use_contrastive=True
        )
        sensitivity.append({
            "tail_noise_std": noise_std,
            "raw_alignment": cal_stat["mean_raw_alignment"],
            "calibrated_alignment": cal_stat["mean_calibrated_alignment"],
            "tail_hits1_without_cal": m_no_cal["tail_hits_at_1"],
            "tail_hits1_with_cal": m_with_cal["tail_hits_at_1"],
            "overall_hits1_without_cal": m_no_cal["hits_at_1"],
            "overall_hits1_with_cal": m_with_cal["hits_at_1"],
        })
        print(
            f"  noise={noise_std:.2f} | cos: {cal_stat['mean_raw_alignment']:.3f}->{cal_stat['mean_calibrated_alignment']:.3f} | "
            f"Tail Hits@1: {m_no_cal['tail_hits_at_1']:.1f}% -> {m_with_cal['tail_hits_at_1']:.1f}%"
        )

    final_cal_summary = reasoner.emb_engine.calibrate(lambda_cal=reasoner.ga_params.lambda_cal)

    payload = {
        "meta": {
            "project": "AgriAI-Reasoner",
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "dataset_stats": ds_stats,
        "calibration_summary": final_cal_summary,
        "ga_optimization": ga_out,
        "test_benchmark": test_bench,
        "full_benchmark": all_bench,
        "calibration_sensitivity": sensitivity,
    }

    out_path = os.path.join(exp_dir, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nSaved complete experiment results to: {out_path}")


if __name__ == "__main__":
    main()
