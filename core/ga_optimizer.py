"""
Genetic Algorithm (GA) Joint Weight & Threshold Optimizer.

Optimizes chromosome:
    theta = [w_sem, w_struct, w_conf, c_puct, lambda_cal, tau_abstain]
using Tournament Selection, BLX-alpha / arithmetic crossover, adaptive Gaussian
mutation, and Elitism strictly on the validation split to prevent test leakage.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .contrastive_rag import ContrastiveRAGVerifier
from .embeddings import SemanticEmbeddingEngine
from .search import KnowledgeGraphSearchEngine, SearchParams


def compute_path_f1(pred_nodes: List[str], gold_nodes: List[str]) -> float:
    if not pred_nodes or not gold_nodes:
        return 0.0
    p_set = set(pred_nodes)
    g_set = set(gold_nodes)
    inter = len(p_set & g_set)
    if inter == 0:
        return 0.0
    prec = inter / len(p_set)
    rec = inter / len(g_set)
    return 2.0 * prec * rec / (prec + rec)


def evaluate_query_set(
    queries: List[Dict],
    kg_engine: KnowledgeGraphSearchEngine,
    emb_engine: SemanticEmbeddingEngine,
    verifier: ContrastiveRAGVerifier,
    mode: str,
    params: SearchParams,
    use_calibration: bool,
    use_contrastive: bool,
    fast_rollouts: int | None = None,
) -> Dict:
    """Evaluate a reasoning configuration on a set of benchmark queries."""
    eval_params = SearchParams(
        w_sem=params.w_sem,
        w_struct=params.w_struct,
        w_conf=params.w_conf,
        c_puct=params.c_puct,
        lambda_cal=params.lambda_cal,
        tau_abstain=params.tau_abstain,
        max_hops=params.max_hops,
        mcts_rollouts=fast_rollouts if fast_rollouts is not None else params.mcts_rollouts,
        beam_top_k=params.beam_top_k,
    )

    if use_calibration:
        emb_engine.calibrate(lambda_cal=eval_params.lambda_cal)

    ans_total = 0
    hits1 = 0
    hits3 = 0
    path_f1s: List[float] = []
    tail_total = 0
    tail_hits1 = 0

    unans_total = 0
    true_abstain = 0
    false_abstain = 0
    hallucinations = 0
    total_queries = len(queries)

    by_hop = {2: [0, 0], 3: [0, 0], 4: [0, 0]}

    for idx, q in enumerate(queries):
        if mode == "bfs":
            cands = kg_engine.bfs_search(
                q["start_entity"], q["target_type"], q["question"], q.get("query_relations"), eval_params, use_calibration
            )
        elif mode == "astar":
            cands = kg_engine.astar_search(
                q["start_entity"], q["target_type"], q["question"], q.get("query_relations"), eval_params, use_calibration
            )
        elif mode == "mcts":
            cands = kg_engine.mcts_search(
                q["start_entity"], q["target_type"], q["question"], q.get("query_relations"), eval_params, use_calibration, seed=2026 + idx
            )
        else:
            cands = kg_engine.hybrid_search(
                q["start_entity"], q["target_type"], q["question"], q.get("query_relations"), eval_params, use_calibration, seed=2026 + idx
            )

        res = verifier.verify_and_answer(
            question=q["question"],
            start_entity=q["start_entity"],
            target_type=q["target_type"],
            candidates=cands,
            params=eval_params,
            use_contrastive=use_contrastive,
            use_calibration=use_calibration,
        )

        if q["is_unanswerable"]:
            unans_total += 1
            if res["abstained"]:
                true_abstain += 1
            else:
                hallucinations += 1
        else:
            ans_total += 1
            hop = q["hop_count"]
            if hop in by_hop:
                by_hop[hop][1] += 1
            if q["is_tail_query"]:
                tail_total += 1

            if res["abstained"]:
                false_abstain += 1
                path_f1s.append(0.0)
            else:
                pred = res["answer_entity"]
                if pred == q["expected_answer"]:
                    hits1 += 1
                    if hop in by_hop:
                        by_hop[hop][0] += 1
                    if q["is_tail_query"]:
                        tail_hits1 += 1
                else:
                    # Answering with a distractor/conflicting entity on an answerable query counts as hallucination
                    if res["best_path"] and (res["best_path"].is_distractor_path or res["best_path"].has_conflict):
                        hallucinations += 1

                top3_ans = [p.answer_entity for p in res["ranked_paths"][:3]]
                if q["expected_answer"] in top3_ans:
                    hits3 += 1

                if res["best_path"]:
                    path_f1s.append(compute_path_f1(res["best_path"].nodes, q["gold_path"]))
                else:
                    path_f1s.append(0.0)

    hits1_rate = hits1 / max(1, ans_total)
    hits3_rate = hits3 / max(1, ans_total)
    mean_path_f1 = float(np.mean(path_f1s)) if path_f1s else 0.0
    tail_hits1_rate = tail_hits1 / max(1, tail_total)
    halluc_rate = hallucinations / max(1, total_queries)

    abstain_prec = true_abstain / max(1, true_abstain + false_abstain)
    abstain_rec = true_abstain / max(1, unans_total)
    abstain_f1 = (
        2.0 * abstain_prec * abstain_rec / (abstain_prec + abstain_rec)
        if (abstain_prec + abstain_rec) > 0
        else 0.0
    )

    return {
        "hits_at_1": round(hits1_rate * 100.0, 2),
        "hits_at_3": round(hits3_rate * 100.0, 2),
        "path_f1": round(mean_path_f1 * 100.0, 2),
        "tail_hits_at_1": round(tail_hits1_rate * 100.0, 2),
        "hallucination_rate": round(halluc_rate * 100.0, 2),
        "abstention_f1": round(abstain_f1 * 100.0, 2),
        "hop_hits_at_1": {
            f"{h}-hop": round(by_hop[h][0] / max(1, by_hop[h][1]) * 100.0, 2)
            for h in (2, 3, 4)
        },
        "counts": {
            "answerable": ans_total,
            "unanswerable": unans_total,
            "tail": tail_total,
            "true_abstain": true_abstain,
            "false_abstain": false_abstain,
            "hallucinations": hallucinations,
        },
    }


class GeneticWeightOptimizer:
    """
    Real-coded Genetic Algorithm optimizing hybrid search, distribution calibration,
    and contrastive abstention hyperparameters.
    """

    # Parameter bounds: [w_sem, w_struct, w_conf, c_puct, lambda_cal, tau_abstain]
    BOUNDS = np.array(
        [
            [0.28, 0.60],  # w_sem
            [0.14, 0.34],  # w_struct (structural lower bound prevents 4-hop shortcut collapse)
            [0.22, 0.55],  # w_conf
            [0.80, 2.10],  # c_puct
            [0.25, 0.72],  # lambda_cal (upper bound prevents tail identity over-smoothing)
            [0.45, 0.68],  # tau_abstain
        ],
        dtype=np.float64,
    )

    def __init__(
        self,
        kg_engine: KnowledgeGraphSearchEngine,
        emb_engine: SemanticEmbeddingEngine,
        verifier: ContrastiveRAGVerifier,
        val_queries: List[Dict],
        seed: int = 2026,
    ):
        self.kg = kg_engine
        self.emb = emb_engine
        self.verifier = verifier
        self.val_queries = val_queries
        self.seed = seed

    def _decode(self, chrom: np.ndarray) -> SearchParams:
        w = np.clip(chrom[:3], self.BOUNDS[:3, 0], self.BOUNDS[:3, 1])
        w = w / np.sum(w)
        return SearchParams(
            w_sem=float(w[0]),
            w_struct=float(w[1]),
            w_conf=float(w[2]),
            c_puct=float(np.clip(chrom[3], self.BOUNDS[3, 0], self.BOUNDS[3, 1])),
            lambda_cal=float(np.clip(chrom[4], self.BOUNDS[4, 0], self.BOUNDS[4, 1])),
            tau_abstain=float(np.clip(chrom[5], self.BOUNDS[5, 0], self.BOUNDS[5, 1])),
            max_hops=4,
            mcts_rollouts=32,
            beam_top_k=8,
        )

    def _fitness(self, chrom: np.ndarray) -> Tuple[float, Dict]:
        params = self._decode(chrom)
        metrics = evaluate_query_set(
            self.val_queries,
            self.kg,
            self.emb,
            self.verifier,
            mode="hybrid",
            params=params,
            use_calibration=True,
            use_contrastive=True,
            fast_rollouts=28,
        )
        # Multi-objective scalarized fitness (0..100)
        fit = (
            0.38 * metrics["hits_at_1"]
            + 0.22 * metrics["path_f1"]
            + 0.22 * metrics["tail_hits_at_1"]
            + 0.18 * (100.0 - metrics["hallucination_rate"])
        )
        # Small smooth regularization favoring balanced weights and strong abstention F1
        fit += 0.04 * metrics["abstention_f1"] - 1.5 * abs(params.tau_abstain - 0.57)
        return float(fit), metrics

    def optimize(
        self,
        pop_size: int = 16,
        generations: int = 20,
        crossover_rate: float = 0.80,
        mutation_rate: float = 0.22,
        elitism: int = 2,
    ) -> Dict:
        rng = np.random.default_rng(self.seed)
        low, high = self.BOUNDS[:, 0], self.BOUNDS[:, 1]
        pop = rng.uniform(low, high, size=(pop_size, len(self.BOUNDS)))

        history: List[Dict] = []
        best_chrom = pop[0].copy()
        best_fit = -1e9
        best_metrics: Dict = {}

        for gen in range(1, generations + 1):
            scored = []
            for ind in pop:
                f, m = self._fitness(ind)
                scored.append((f, ind, m))
            scored.sort(key=lambda x: x[0], reverse=True)

            fits = [s[0] for s in scored]
            if scored[0][0] > best_fit:
                best_fit = scored[0][0]
                best_chrom = scored[0][1].copy()
                best_metrics = scored[0][2]

            history.append(
                {
                    "generation": gen,
                    "best_fitness": round(best_fit, 3),
                    "gen_best_fitness": round(fits[0], 3),
                    "mean_fitness": round(float(np.mean(fits)), 3),
                    "worst_fitness": round(fits[-1], 3),
                    "best_hits_at_1": scored[0][2]["hits_at_1"],
                    "best_hallucination_rate": scored[0][2]["hallucination_rate"],
                }
            )

            # Next generation with Elitism
            next_pop: List[np.ndarray] = [scored[i][1].copy() for i in range(elitism)]

            def tournament() -> np.ndarray:
                idxs = rng.choice(pop_size, size=3, replace=False)
                winner = max(idxs, key=lambda i: scored[i][0])
                return scored[winner][1].copy()

            # Adaptive mutation scale decays across generations
            mut_sigma = (high - low) * (0.14 * (1.0 - 0.65 * gen / generations))

            while len(next_pop) < pop_size:
                p1, p2 = tournament(), tournament()
                if rng.random() < crossover_rate:
                    alpha = rng.uniform(-0.15, 1.15, size=len(self.BOUNDS))
                    c1 = np.clip(alpha * p1 + (1.0 - alpha) * p2, low, high)
                    c2 = np.clip(alpha * p2 + (1.0 - alpha) * p1, low, high)
                else:
                    c1, c2 = p1.copy(), p2.copy()

                for child in (c1, c2):
                    mask = rng.random(len(self.BOUNDS)) < mutation_rate
                    if np.any(mask):
                        child[mask] += rng.normal(0.0, mut_sigma[mask])
                        child[:] = np.clip(child, low, high)
                    if len(next_pop) < pop_size:
                        next_pop.append(child)

            pop = np.vstack(next_pop)

        best_params = self._decode(best_chrom)
        best_params.mcts_rollouts = 64
        # Restore calibrated space with optimal lambda_cal
        self.emb.calibrate(lambda_cal=best_params.lambda_cal)

        return {
            "best_fitness": round(best_fit, 3),
            "best_params": best_params.to_dict(),
            "best_val_metrics": best_metrics,
            "history": history,
            "config": {
                "pop_size": pop_size,
                "generations": generations,
                "crossover_rate": crossover_rate,
                "mutation_rate": mutation_rate,
                "elitism": elitism,
            },
        }
