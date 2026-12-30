"""
Unified High-Level Pipeline for AgriAI-Reasoner:
  Knowledge Graph -> Few-Shot Calibration -> Hybrid A*/MCTS Search -> GA Params -> Contrastive RAG Verification.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Tuple

from .contrastive_rag import ContrastiveRAGVerifier
from .embeddings import SemanticEmbeddingEngine
from .ga_optimizer import GeneticWeightOptimizer, evaluate_query_set
from .search import KnowledgeGraphSearchEngine, SearchParams


TYPE_KEYWORDS: Dict[str, List[str]] = {
    "Treatment": ["防治", "防控", "施药", "喷雾", "喷施", "药剂", "措施", "治理", "方案", "策略", "治愈", "根治", "育种", "灌根", "除湿", "滴灌", "洗碱", "防霜"],
    "Sensor": ["传感器", "设备", "感知", "监测", "成像", "遥感", "相机", "捕捉", "雷达", "节点", "仪器", "检测"],
    "AIModel": ["模型", "算法", "神经网络", "检测模型", "网络", "模块", "校准", "主干", "分类", "分割", "反演", "ViT", "YOLO", "ResNet", "PINN", "ACO", "PSO"],
    "Deployment": ["平台", "终端", "边缘", "部署", "硬件", "盒子", "网关", "控制器", "工作站", "系统", "无人机", "机器人", "阀门", "小程序", "推送"],
    "Symptom": ["症状", "表型", "表现", "特征", "病斑"],
    "DiseasePest": ["病害", "虫害", "什么病", "确诊", "胁迫"],
}


class AgriAIReasoner:
    def __init__(self, data_dir: str, tail_noise_std: float = 0.58):
        self.data_dir = data_dir
        kg_path = os.path.join(data_dir, "agri_ai_kg.json")
        q_path = os.path.join(data_dir, "benchmark_queries.json")

        with open(kg_path, "r", encoding="utf-8") as f:
            self.kg_data = json.load(f)
        with open(q_path, "r", encoding="utf-8") as f:
            self.queries: List[Dict] = json.load(f)

        self.entities = self.kg_data["entities"]
        self.edges = self.kg_data["edges"]
        self.relations = self.kg_data["relations"]

        self.emb_engine = SemanticEmbeddingEngine(
            self.entities, self.edges, self.relations, dim=64, tail_noise_std=tail_noise_std, seed=2026
        )
        self.kg_engine = KnowledgeGraphSearchEngine(self.entities, self.edges, self.emb_engine)
        self.verifier = ContrastiveRAGVerifier(self.kg_engine, self.emb_engine)

        # Default pre-GA parameters and GA-optimized parameters (populated when GA runs or loaded from results.json)
        self.default_params = SearchParams(
            w_sem=0.45, w_struct=0.20, w_conf=0.35, c_puct=1.35, lambda_cal=0.62, tau_abstain=0.56
        )
        self.ga_params = SearchParams(
            w_sem=0.48, w_struct=0.16, w_conf=0.36, c_puct=1.42, lambda_cal=0.68, tau_abstain=0.57
        )
        self.ga_history: List[Dict] = []

        # Load persisted GA optimal params if experiments/results.json exists
        results_path = os.path.join(os.path.dirname(data_dir), "experiments", "results.json")
        if os.path.exists(results_path):
            try:
                with open(results_path, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                bp = saved.get("ga_optimization", {}).get("best_params")
                if bp:
                    self.ga_params = SearchParams(
                        w_sem=bp["w_sem"],
                        w_struct=bp["w_struct"],
                        w_conf=bp["w_conf"],
                        c_puct=bp["c_puct"],
                        lambda_cal=bp["lambda_cal"],
                        tau_abstain=bp["tau_abstain"],
                    )
                    self.emb_engine.calibrate(lambda_cal=self.ga_params.lambda_cal)
                self.ga_history = saved.get("ga_optimization", {}).get("history", [])
            except Exception:
                pass

    def resolve_query_entities(
        self, question: str, start_entity: Optional[str] = None, target_type: Optional[str] = None
    ) -> Tuple[str, str, List[str]]:
        """Auto-detect start entity and target entity type from free-form Chinese/English questions."""
        resolved_start = start_entity
        if not resolved_start or resolved_start not in self.kg_engine.entities:
            # Prefer longest exact entity/alias match appearing earliest in the question
            candidates = []
            for e in self.entities:
                names = [e["name"]] + list(e.get("aliases") or [])
                for nm in names:
                    if nm and len(nm) >= 2 and nm in question:
                        pos = question.index(nm)
                        # Prefer Crops/Environment/Symptoms/DiseasePest as natural starting points
                        role_bonus = 20 if e["etype"] in ("Crop", "Environment", "Symptom", "DiseasePest") else 0
                        candidates.append((role_bonus + len(nm) * 3 - pos * 0.25, e["id"]))
            if candidates:
                candidates.sort(reverse=True)
                resolved_start = candidates[0][1]
            else:
                # Semantic fallback
                qvec = self.emb_engine.encode_text(question)
                resolved_start = max(
                    self.entities,
                    key=lambda e: self.emb_engine.cosine(qvec, self.emb_engine.get_entity_vec(e["id"], True)),
                )["id"]

        resolved_type = target_type
        if not resolved_type:
            # Look at the second half of the question (usually holds the asked target type)
            tail_part = question[len(question) // 3 :]
            best_t = ("Treatment", -1)
            for etype, kws in TYPE_KEYWORDS.items():
                score = sum(2 if kw in tail_part else (1 if kw in question else 0) for kw in kws)
                if score > best_t[1]:
                    best_t = (etype, score)
            resolved_type = best_t[0] if best_t[1] > 0 else "Treatment"

        # Infer helpful relation hints
        rel_hints: List[str] = []
        start_type = self.kg_engine.entities[resolved_start]["etype"]
        if start_type == "Crop":
            rel_hints.append("susceptible_to")
        elif start_type == "Environment":
            rel_hints.append("aggravated_by")
        elif start_type == "Symptom":
            rel_hints.append("related_variant")
        if resolved_type == "Treatment":
            rel_hints.append("recommends")
        elif resolved_type == "Sensor":
            rel_hints.append("detected_by")
        elif resolved_type == "AIModel":
            rel_hints.extend(["detected_by", "processed_by", "optimized_by"])
        elif resolved_type == "Deployment":
            rel_hints.extend(["recommends", "processed_by", "deployed_on"])

        return resolved_start, resolved_type, rel_hints

    def reason(
        self,
        question: str,
        mode: str = "full",
        start_entity: Optional[str] = None,
        target_type: Optional[str] = None,
        preferred_relations: Optional[List[str]] = None,
    ) -> Dict:
        """
        Execute multi-hop reasoning under one of 6 modes:
          - bfs
          - astar
          - mcts
          - hybrid
          - hybrid_cal
          - full (Hybrid A*+MCTS + GA optimal weights + Few-Shot Cal + Contrastive RAG Guard)
        """
        t0 = time.perf_counter()
        s_ent, t_type, auto_rels = self.resolve_query_entities(question, start_entity, target_type)
        rels = preferred_relations if preferred_relations else auto_rels

        if mode == "full":
            params = self.ga_params
            use_cal = True
            use_con = True
            search_mode = "hybrid"
        elif mode == "hybrid_cal":
            params = self.default_params
            use_cal = True
            use_con = False
            search_mode = "hybrid"
        elif mode == "hybrid":
            params = self.default_params
            use_cal = False
            use_con = False
            search_mode = "hybrid"
        elif mode == "mcts":
            params = self.default_params
            use_cal = False
            use_con = False
            search_mode = "mcts"
        elif mode == "astar":
            params = self.default_params
            use_cal = False
            use_con = False
            search_mode = "astar"
        else:
            params = self.default_params
            use_cal = False
            use_con = False
            search_mode = "bfs"

        if use_cal:
            self.emb_engine.calibrate(lambda_cal=params.lambda_cal)

        if search_mode == "bfs":
            cands = self.kg_engine.bfs_search(s_ent, t_type, question, rels, params, use_cal)
        elif search_mode == "astar":
            cands = self.kg_engine.astar_search(s_ent, t_type, question, rels, params, use_cal)
        elif search_mode == "mcts":
            cands = self.kg_engine.mcts_search(s_ent, t_type, question, rels, params, use_cal)
        else:
            cands = self.kg_engine.hybrid_search(s_ent, t_type, question, rels, params, use_cal)

        res = self.verifier.verify_and_answer(
            question=question,
            start_entity=s_ent,
            target_type=t_type,
            candidates=cands,
            params=params,
            use_contrastive=use_con,
            use_calibration=use_cal,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        def serialize_path(p) -> Dict:
            return {
                "nodes": [
                    {
                        "id": nid,
                        "name": self.kg_engine.entities[nid]["name"],
                        "etype": self.kg_engine.entities[nid]["etype"],
                        "is_tail": self.kg_engine.entities[nid].get("is_tail", False),
                    }
                    for nid in p.nodes
                ],
                "edges": [
                    {
                        "source": e["source"],
                        "source_name": self.kg_engine.entities[e["source"]]["name"],
                        "relation": e["relation"],
                        "relation_desc": self.relations.get(e["relation"], e["relation"]),
                        "target": e["target"],
                        "target_name": self.kg_engine.entities[e["target"]]["name"],
                        "confidence": e["confidence"],
                        "evidence": e["evidence"],
                        "is_distractor": e.get("is_distractor", False),
                    }
                    for e in p.edges
                ],
                "source_algo": p.source_algo,
                "hops": p.hops,
                "raw_score": round(p.raw_score, 4),
                "semantic_score": round(p.semantic_score, 4),
                "confidence_score": round(p.confidence_score, 4),
                "contrastive_score": round(p.contrastive_score, 4),
                "has_conflict": p.has_conflict,
                "is_distractor_path": p.is_distractor_path,
                "expanded_nodes": p.expanded_nodes,
            }

        # Collect calibration diagnostics for any tail entities touched along top paths
        touched_ids = set([s_ent])
        for p in res["ranked_paths"][:3]:
            touched_ids.update(p.nodes)
        cal_details = [
            self.emb_engine.calibration_diagnostics[nid]
            for nid in touched_ids
            if nid in self.emb_engine.calibration_diagnostics
        ]

        return {
            "mode": mode,
            "question": question,
            "start_entity": {
                "id": s_ent,
                "name": self.kg_engine.entities[s_ent]["name"],
                "etype": self.kg_engine.entities[s_ent]["etype"],
                "is_tail": self.kg_engine.entities[s_ent].get("is_tail", False),
            },
            "target_type": t_type,
            "abstained": res["abstained"],
            "answer_entity": res["answer_entity"],
            "answer_name": res["answer_name"],
            "contrastive_margin": res["contrastive_margin"],
            "hallucination_risk": res["hallucination_risk"],
            "abstain_reason": res["abstain_reason"],
            "conflict_detail": res.get("conflict_detail"),
            "explanation": res["explanation"],
            "best_path": serialize_path(res["best_path"]) if res["best_path"] else None,
            "candidate_paths": [serialize_path(p) for p in res["ranked_paths"][:5]],
            "calibration_diagnostics": cal_details,
            "params_used": params.to_dict(),
            "latency_ms": latency_ms,
        }

    def run_ga_optimization(self, pop_size: int = 16, generations: int = 20) -> Dict:
        val_queries = [q for q in self.queries if q["split"] == "val"]
        opt = GeneticWeightOptimizer(self.kg_engine, self.emb_engine, self.verifier, val_queries, seed=2026)
        out = opt.optimize(pop_size=pop_size, generations=generations)
        bp = out["best_params"]
        self.ga_params = SearchParams(
            w_sem=bp["w_sem"],
            w_struct=bp["w_struct"],
            w_conf=bp["w_conf"],
            c_puct=bp["c_puct"],
            lambda_cal=bp["lambda_cal"],
            tau_abstain=bp["tau_abstain"],
        )
        self.ga_history = out["history"]
        self.emb_engine.calibrate(lambda_cal=self.ga_params.lambda_cal)
        return out

    def run_benchmark(self, split: str = "test") -> Dict:
        subset = self.queries if split == "all" else [q for q in self.queries if q["split"] == split]
        configs = [
            ("BFS Baseline", "bfs", self.default_params, False, False),
            ("A* Only", "astar", self.default_params, False, False),
            ("MCTS Only", "mcts", self.default_params, False, False),
            ("Hybrid A*+MCTS", "hybrid", self.default_params, False, False),
            ("Hybrid + Few-Shot Cal", "hybrid", self.default_params, True, False),
            ("Full Framework (Ours)", "hybrid", self.ga_params, True, True),
        ]
        results = []
        for label, mode, params, use_cal, use_con in configs:
            t0 = time.perf_counter()
            m = evaluate_query_set(
                subset, self.kg_engine, self.emb_engine, self.verifier, mode, params, use_cal, use_con
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            m["avg_latency_ms"] = round(elapsed_ms / max(1, len(subset)), 2)
            m["model"] = label
            results.append(m)
        return {"split": split, "num_queries": len(subset), "methods": results}
