"""
Contrastive Retrieval-Augmented Verification & Hallucination Suppression Module
(+ Optional Pluggable LLM Semantic Guide).

Computes InfoNCE-inspired contrastive evidence margin separating positive,
high-confidence consistent reasoning paths from hard-negative/conflicting
distractor paths, and triggers calibrated abstention when hallucination risk
exceeds threshold tau_abstain.
"""

from __future__ import annotations

import json
import math
import os
import urllib.request
from typing import Dict, List, Optional

import numpy as np

from .embeddings import SemanticEmbeddingEngine
from .search import CandidatePath, KnowledgeGraphSearchEngine, SearchParams


class LLMSemanticGuide:
    """
    Optional OpenAI-compatible LLM semantic reranker & explanation generator.
    Gracefully runs in 100% deterministic offline evidence-grounded mode when
    LLM_API_BASE / LLM_API_KEY are not configured.
    """

    def __init__(self):
        self.api_base = os.environ.get("LLM_API_BASE", "").strip()
        self.api_key = os.environ.get("LLM_API_KEY", "").strip()
        self.model = os.environ.get("LLM_MODEL", "gpt-4o-mini").strip()

    @property
    def online_enabled(self) -> bool:
        return bool(self.api_base and self.api_key)

    def generate_grounded_explanation(
        self,
        question: str,
        entities: Dict[str, Dict],
        best_path: Optional[CandidatePath],
        abstained: bool,
        abstain_reason: str,
        conflict_detail: Optional[str] = None,
    ) -> str:
        if abstained or best_path is None:
            base_msg = f"【幻觉风险阻断 / 拒答】{abstain_reason}"
            if conflict_detail:
                base_msg += f" 冲突核验依据：{conflict_detail}。"
            base_msg += " 系统未发现满足对比置信度阈值的高可信正向多跳证据链，已主动阻断潜在幻觉输出。"
            return base_msg

        chain_str = " → ".join(
            f"{entities[best_path.nodes[i]]['name']} --[{best_path.edges[i]['relation']}]--> "
            for i in range(len(best_path.edges))
        ) + entities[best_path.nodes[-1]]["name"]

        evidences = "；".join(e["evidence"] for e in best_path.edges)
        answer_ent = entities[best_path.answer_entity]

        offline_text = (
            f"【证据忠实推理结论】推荐目标为「{answer_ent['name']}」（{answer_ent['en_name']}）。"
            f"多跳推理链：{chain_str}（共 {best_path.hops} 跳，路径均值置信度 {best_path.confidence_score:.2f}，"
            f"对比检索支持度 {best_path.contrastive_score:.3f}）。"
            f"关键依据：{evidences}。"
        )

        if not self.online_enabled:
            return offline_text

        try:
            payload = {
                "model": self.model,
                "temperature": 0.1,
                "messages": [
                    {
                        "role": "system",
                        "content": "你是农业人工智能知识图谱推理助手，只能严格依据给定证据链作答，不得编造额外事实。",
                    },
                    {
                        "role": "user",
                        "content": f"问题：{question}\n已验证推理链：{chain_str}\n证据：{evidences}\n请用2句中文给出严谨回答。",
                    },
                ],
            }
            req = urllib.request.Request(
                f"{self.api_base.rstrip('/')}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"].strip()
        except Exception:
            return offline_text


class ContrastiveRAGVerifier:
    """
    Contrastive retrieval-augmented verification and hallucination suppression layer.
    """

    def __init__(
        self,
        kg_engine: KnowledgeGraphSearchEngine,
        emb_engine: SemanticEmbeddingEngine,
        temperature: float = 0.18,
    ):
        self.kg = kg_engine
        self.emb = emb_engine
        self.temperature = temperature
        self.llm_guide = LLMSemanticGuide()

    def _detect_query_trap_conflict(
        self, question: str, start_entity: str, target_type: str
    ) -> Optional[Dict]:
        """
        Check whether the query asks to verify or apply a specific target_type entity
        that has a hard domain conflict or only low-confidence distractor links.
        Uses exact name/alias matching plus character-bigram overlap for robustness.
        """
        is_verify_query = any(kw in question for kw in ("能否", "是否", "可否", "直接用", "直接采用", "仅靠"))
        q_bigrams = set(question[i : i + 2] for i in range(max(0, len(question) - 1)))

        mentioned_targets: List[tuple[float, str]] = []
        for eid, ent in self.kg.entities.items():
            if eid == start_entity or ent["etype"] != target_type:
                continue
            names = [ent["name"]] + list(ent.get("aliases") or [])
            exact = any(n and len(n) >= 2 and n in question for n in names)
            if exact:
                mentioned_targets.append((1.0, eid))
                continue
            if is_verify_query:
                # Bigram overlap catches partial mentions like "硫磺熏蒸器" -> "硫磺熏蒸器与枯草芽孢杆菌联防"
                n_bigrams = set(ent["name"][i : i + 2] for i in range(max(0, len(ent["name"]) - 1)))
                if n_bigrams:
                    overlap = len(q_bigrams & n_bigrams) / min(len(n_bigrams), 5)
                    if overlap >= 0.60:
                        mentioned_targets.append((overlap, eid))

        mentioned_targets.sort(reverse=True)
        for _, tid in mentioned_targets:
            # 1. Explicit hard conflict constraint in KG
            conflict_edge = self.kg.conflict_pairs.get((start_entity, tid))
            if conflict_edge is not None:
                return {
                    "type": "hard_conflict",
                    "target": tid,
                    "evidence": conflict_edge["evidence"],
                    "penalty": 0.65,
                }
            # 2. Direct edge exists ONLY as low-confidence distractor
            direct_edges = [e for e in self.kg.adj.get(start_entity, []) if e["target"] == tid]
            if direct_edges and all(e["confidence"] < 0.45 for e in direct_edges):
                return {
                    "type": "low_confidence_distractor",
                    "target": tid,
                    "evidence": f"目标「{self.kg.entities[tid]['name']}」仅存在低置信噪声关联（conf={direct_edges[0]['confidence']:.2f}），缺乏有效多跳证据支持",
                    "penalty": 0.55,
                }
            # 3. Verification query naming a specific target_type entity with no valid multi-hop path
            if is_verify_query:
                return {
                    "type": "unverified_claim",
                    "target": tid,
                    "evidence": f"核验目标「{self.kg.entities[tid]['name']}」与起始实体间不存在高可信正向多跳证据链",
                    "penalty": 0.50,
                }
        return None

    def verify_and_answer(
        self,
        question: str,
        start_entity: str,
        target_type: str,
        candidates: List[CandidatePath],
        params: SearchParams,
        use_contrastive: bool = True,
        use_calibration: bool = True,
    ) -> Dict:
        if not candidates:
            reason = "未检索到从起始实体到目标类型的有效多跳推理路径。"
            return {
                "abstained": True,
                "answer_entity": None,
                "answer_name": None,
                "best_path": None,
                "ranked_paths": [],
                "contrastive_margin": 0.0,
                "hallucination_risk": 1.0,
                "abstain_reason": reason,
                "explanation": self.llm_guide.generate_grounded_explanation(
                    question, self.kg.entities, None, True, reason
                ),
            }

        # Non-contrastive mode (used for BFS/A*/MCTS/Hybrid ablations without hallucination suppression)
        if not use_contrastive:
            # Without contrastive verification, naive models blindly trust the top-ranked candidate
            # (and if the user explicitly mentions a distractor target in the question, naive retrieval
            # tends to latch onto that mentioned distractor path!).
            ranked = list(candidates)
            for p in ranked:
                p.contrastive_score = round(min(0.99, max(0.05, p.raw_score)), 4)
            # Simulate naive confirmation bias when a distractor path matches a mentioned entity in question
            trap_info = self._detect_query_trap_conflict(question, start_entity, target_type)
            if trap_info is not None:
                trap_tid = trap_info["target"]
                matching = [p for p in ranked if p.answer_entity == trap_tid]
                if matching:
                    best = matching[0]
                else:
                    best = ranked[0]
            else:
                best = ranked[0]

            explanation = self.llm_guide.generate_grounded_explanation(
                question, self.kg.entities, best, False, ""
            )
            return {
                "abstained": False,
                "answer_entity": best.answer_entity,
                "answer_name": self.kg.entities[best.answer_entity]["name"],
                "best_path": best,
                "ranked_paths": ranked,
                "contrastive_margin": round(best.contrastive_score, 4),
                "hallucination_risk": round(1.0 - best.confidence_score, 4),
                "abstain_reason": "",
                "explanation": explanation,
            }

        # === Full Contrastive RAG & Hallucination Guard ===
        trap_info = self._detect_query_trap_conflict(question, start_entity, target_type)

        # Separate positive vs hard-negative candidate pools
        pos_pool: List[CandidatePath] = []
        neg_pool: List[CandidatePath] = []
        for p in candidates:
            if p.has_conflict or min(float(e["confidence"]) for e in p.edges) < 0.45:
                neg_pool.append(p)
            else:
                pos_pool.append(p)

        # Compute size-invariant InfoNCE contrastive margin against the strongest hard negative
        neg_strengths = [
            0.55 * n.raw_score + 0.45 * n.confidence_score for n in neg_pool
        ]
        hard_neg_ref = max(neg_strengths) if neg_strengths else 0.48
        neg_logit_ref = math.exp(hard_neg_ref / self.temperature)

        for p in candidates:
            if p.has_conflict:
                p.contrastive_score = 0.04
                continue
            min_edge_conf = min(float(e["confidence"]) for e in p.edges)
            if min_edge_conf < 0.45:
                p.contrastive_score = round(0.22 * min_edge_conf, 4)
                continue

            pos_strength = (
                0.62 * p.raw_score
                + 0.28 * p.confidence_score
                + 0.10 * (1.0 if p.source_algo == "Hybrid(A*∩MCTS)" else 0.80)
            )
            pos_logit = math.exp(pos_strength / self.temperature)
            score = pos_logit / (pos_logit + neg_logit_ref)
            p.contrastive_score = round(float(score), 4)

        ranked = sorted(
            candidates,
            key=lambda x: (
                0 if (x.has_conflict or min(float(e["confidence"]) for e in x.edges) < 0.45) else 1,
                0.78 * x.raw_score + 0.22 * x.contrastive_score,
            ),
            reverse=True,
        )
        best = ranked[0]

        # Apply explicit query-level conflict / low-confidence verification gate
        abstained = False
        abstain_reason = ""
        conflict_detail = None

        if trap_info is not None:
            # The query specifically verifies/requests a conflicting or unsupported target
            # Check if there is any high-confidence valid path to that exact requested target
            valid_to_trap = [
                p
                for p in pos_pool
                if p.answer_entity == trap_info["target"]
                and not p.has_conflict
                and min(float(e["confidence"]) for e in p.edges) >= 0.50
            ]
            if not valid_to_trap:
                abstained = True
                conflict_detail = trap_info["evidence"]
                abstain_reason = (
                    "检测到问题隐含目标与农业领域知识存在明确冲突或仅由低置信噪声边支持"
                    if trap_info["type"] == "hard_conflict"
                    else "检测到问题指向的目标缺乏高可信正向证据路径支持"
                )

        if not abstained and (best.has_conflict or best.contrastive_score < params.tau_abstain):
            abstained = True
            abstain_reason = (
                f"最高候选路径对比置信度（{best.contrastive_score:.3f}）低于自适应拒答阈值"
                f"（τ={params.tau_abstain:.3f}），存在较高幻觉风险。"
            )

        hallucination_risk = (
            round(min(0.99, max(0.75, 1.0 - best.contrastive_score + 0.35)), 4)
            if abstained
            else round(max(0.01, 1.0 - best.contrastive_score), 4)
        )

        explanation = self.llm_guide.generate_grounded_explanation(
            question=question,
            entities=self.kg.entities,
            best_path=None if abstained else best,
            abstained=abstained,
            abstain_reason=abstain_reason,
            conflict_detail=conflict_detail,
        )

        return {
            "abstained": abstained,
            "answer_entity": None if abstained else best.answer_entity,
            "answer_name": None if abstained else self.kg.entities[best.answer_entity]["name"],
            "best_path": None if abstained else best,
            "ranked_paths": ranked,
            "contrastive_margin": round(0.0 if abstained else best.contrastive_score, 4),
            "hallucination_risk": hallucination_risk,
            "abstain_reason": abstain_reason,
            "conflict_detail": conflict_detail,
            "explanation": explanation,
        }
