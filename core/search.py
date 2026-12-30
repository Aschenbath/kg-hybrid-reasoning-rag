"""
Hybrid Multi-Hop Knowledge Graph Search Engine:
  - BFS Baseline (uninformed breadth-first search)
  - A* Heuristic Search (semantic + structural + confidence cost-to-go)
  - UCT/PUCT Monte Carlo Tree Search (MCTS)
  - Hybrid A* + MCTS Fusion with bounded frontier seeding
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .embeddings import SemanticEmbeddingEngine


@dataclass
class SearchParams:
    w_sem: float = 0.45
    w_struct: float = 0.20
    w_conf: float = 0.35
    c_puct: float = 1.35
    lambda_cal: float = 0.62
    tau_abstain: float = 0.56
    max_hops: int = 4
    mcts_rollouts: int = 64
    beam_top_k: int = 8

    def to_dict(self) -> Dict:
        return {
            "w_sem": round(self.w_sem, 4),
            "w_struct": round(self.w_struct, 4),
            "w_conf": round(self.w_conf, 4),
            "c_puct": round(self.c_puct, 4),
            "lambda_cal": round(self.lambda_cal, 4),
            "tau_abstain": round(self.tau_abstain, 4),
        }


@dataclass
class CandidatePath:
    nodes: List[str]
    edges: List[Dict]
    source_algo: str
    raw_score: float
    semantic_score: float
    confidence_score: float
    has_conflict: bool = False
    is_distractor_path: bool = False
    contrastive_score: float = 0.0
    expanded_nodes: int = 0

    @property
    def answer_entity(self) -> str:
        return self.nodes[-1]

    @property
    def hops(self) -> int:
        return len(self.edges)


class KnowledgeGraphSearchEngine:
    def __init__(self, entities: List[Dict], edges: List[Dict], emb_engine: SemanticEmbeddingEngine):
        self.entities = {e["id"]: e for e in entities}
        self.edges = edges
        self.emb = emb_engine

        self.adj: Dict[str, List[Dict]] = defaultdict(list)
        self.conflict_pairs: Dict[Tuple[str, str], Dict] = {}
        self.edge_ev_vecs: Dict[Tuple[str, str, str], np.ndarray] = {}
        for e in edges:
            self.edge_ev_vecs[(e["source"], e["relation"], e["target"])] = self.emb.encode_text(e["evidence"])
            if e.get("is_conflict"):
                self.conflict_pairs[(e["source"], e["target"])] = e
                self.conflict_pairs[(e["target"], e["source"])] = e
            else:
                self.adj[e["source"]].append(e)

        # Precompute minimum hop distances to each entity type for admissible structural heuristic h_struct
        self.min_hops_to_type: Dict[str, Dict[str, int]] = {}
        self._precompute_type_distances()

    def _precompute_type_distances(self) -> None:
        rev_adj: Dict[str, List[str]] = defaultdict(list)
        for e in self.edges:
            if not e.get("is_conflict") and e["confidence"] >= 0.45:
                rev_adj[e["target"]].append(e["source"])

        all_types = sorted({e["etype"] for e in self.entities.values()})
        for etype in all_types:
            dist: Dict[str, int] = {}
            q = deque()
            for eid, ent in self.entities.items():
                if ent["etype"] == etype:
                    dist[eid] = 0
                    q.append(eid)
            while q:
                cur = q.popleft()
                for prev in rev_adj.get(cur, []):
                    if prev not in dist:
                        dist[prev] = dist[cur] + 1
                        q.append(prev)
            self.min_hops_to_type[etype] = dist

    def _query_entity_similarity(
        self, query_vec: np.ndarray, eid: str, use_calibration: bool, query_text: str
    ) -> float:
        ent = self.entities[eid]
        evec = self.emb.get_entity_vec(eid, use_calibration=use_calibration)
        cos = self.emb.cosine(query_vec, evec)
        # Mild lexical overlap boost (scaled down when entity is uncalibrated tail to preserve real calibration effect)
        lex_boost = 0.0
        name = ent["name"]
        if name in query_text:
            lex_boost = 0.22
        else:
            for al in ent.get("aliases") or []:
                if al and al in query_text:
                    lex_boost = 0.16
                    break
        if ent.get("is_tail") and not use_calibration:
            lex_boost *= 0.25
        return float(np.clip(0.5 * (cos + 1.0) + lex_boost, 0.0, 1.25))

    def _edge_alignment(
        self,
        edge: Dict,
        query_vec: np.ndarray,
        query_text: str,
        preferred_relations: Optional[List[str]],
        use_calibration: bool,
    ) -> float:
        rvec = self.emb.relation_embeddings.get(edge["relation"])
        rel_sim = 0.5 * (self.emb.cosine(query_vec, rvec) + 1.0) if rvec is not None else 0.5
        if preferred_relations and edge["relation"] in preferred_relations:
            rel_sim += 0.20
        tgt_sim = self._query_entity_similarity(query_vec, edge["target"], use_calibration, query_text)
        ev_vec = self.edge_ev_vecs.get((edge["source"], edge["relation"], edge["target"]))
        ev_sim = 0.5 * (self.emb.cosine(query_vec, ev_vec) + 1.0) if ev_vec is not None else 0.5
        return float(0.30 * rel_sim + 0.42 * tgt_sim + 0.28 * ev_sim)

    def _path_has_conflict(self, nodes: List[str]) -> Tuple[bool, Optional[Dict]]:
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                c = self.conflict_pairs.get((nodes[i], nodes[j]))
                if c is not None:
                    return True, c
        return False, None

    def _score_complete_path(
        self,
        nodes: List[str],
        edges: List[Dict],
        query_vec: np.ndarray,
        query_text: str,
        preferred_relations: Optional[List[str]],
        params: SearchParams,
        use_calibration: bool,
        source_algo: str,
        expanded_nodes: int,
    ) -> CandidatePath:
        if not edges:
            return CandidatePath(nodes, edges, source_algo, 0.0, 0.0, 0.0, False, False, 0.0, expanded_nodes)

        confs = [float(e["confidence"]) for e in edges]
        geo_conf = math.exp(sum(math.log(max(c, 1e-3)) for c in confs) / len(confs))
        min_conf = min(confs)
        conf_score = 0.55 * geo_conf + 0.45 * min_conf

        step_sims = [
            self._edge_alignment(e, query_vec, query_text, preferred_relations, use_calibration)
            for e in edges
        ]
        # Intermediate bridge entities carry crucial context for multi-hop precision
        mid_bonus = 0.0
        if len(nodes) >= 3:
            mid_sims = [
                self._query_entity_similarity(query_vec, nid, use_calibration, query_text)
                for nid in nodes[1:-1]
            ]
            mid_bonus = 0.18 * float(np.mean(mid_sims))

        sem_score = float(np.mean(step_sims)) + mid_bonus
        # Reward well-supported multi-hop evidence chains over shallow spurious shortcuts
        hop_fit = 1.0 - 0.04 * abs(len(edges) - (len(preferred_relations) if preferred_relations else 2))
        has_conflict, _ = self._path_has_conflict(nodes)
        is_distractor = any(e.get("is_distractor") for e in edges)

        total = (
            params.w_sem * sem_score
            + params.w_conf * conf_score
            + params.w_struct * hop_fit
        )
        return CandidatePath(
            nodes=nodes,
            edges=edges,
            source_algo=source_algo,
            raw_score=float(total),
            semantic_score=float(sem_score),
            confidence_score=float(conf_score),
            has_conflict=has_conflict,
            is_distractor_path=is_distractor,
            expanded_nodes=expanded_nodes,
        )

    def bfs_search(
        self,
        start_entity: str,
        target_type: str,
        query_text: str,
        preferred_relations: Optional[List[str]] = None,
        params: Optional[SearchParams] = None,
        use_calibration: bool = False,
    ) -> List[CandidatePath]:
        """Uninformed Breadth-First Search baseline: returns shortest paths first with minimal semantic awareness."""
        params = params or SearchParams()
        query_vec = self.emb.encode_text(query_text)
        queue = deque([([start_entity], [])])
        results: List[CandidatePath] = []
        expanded = 0

        while queue and len(results) < params.beam_top_k * 2 and expanded < 400:
            nodes, path_edges = queue.popleft()
            cur = nodes[-1]
            expanded += 1
            if len(path_edges) >= 1 and self.entities[cur]["etype"] == target_type:
                cand = self._score_complete_path(
                    nodes, path_edges, query_vec, query_text, preferred_relations, params, use_calibration, "BFS", expanded
                )
                # Naive BFS prioritizes shortest path (vulnerable to 1-hop distractor shortcuts!)
                cand.raw_score = 1.0 / (1.0 + 0.35 * len(path_edges)) + 0.15 * cand.semantic_score
                results.append(cand)
                continue
            if len(path_edges) >= params.max_hops:
                continue
            for edge in self.adj.get(cur, []):
                nxt = edge["target"]
                if nxt not in nodes:
                    queue.append((nodes + [nxt], path_edges + [edge]))

        results.sort(key=lambda x: x.raw_score, reverse=True)
        return results[: params.beam_top_k]

    def astar_search(
        self,
        start_entity: str,
        target_type: str,
        query_text: str,
        preferred_relations: Optional[List[str]] = None,
        params: Optional[SearchParams] = None,
        use_calibration: bool = False,
    ) -> List[CandidatePath]:
        """A* Heuristic Search with f(v) = g(v) + h(v)."""
        params = params or SearchParams()
        query_vec = self.emb.encode_text(query_text)
        type_dist = self.min_hops_to_type.get(target_type, {})

        def heuristic(nid: str, depth: int) -> float:
            d_min = type_dist.get(nid, params.max_hops + 1)
            h_struct = min(d_min, params.max_hops + 1) / float(params.max_hops + 1)
            sim = self._query_entity_similarity(query_vec, nid, use_calibration, query_text)
            h_sem = max(0.0, 1.1 - sim)
            return params.w_sem * h_sem + params.w_struct * h_struct + 0.03 * depth

        counter = 0
        pq: List[Tuple[float, int, float, List[str], List[Dict]]] = []
        heapq.heappush(pq, (heuristic(start_entity, 0), counter, 0.0, [start_entity], []))
        results: List[CandidatePath] = []
        seen_paths = set()
        expanded = 0

        while pq and expanded < 140:
            f_val, _, g_val, nodes, path_edges = heapq.heappop(pq)
            cur = nodes[-1]
            expanded += 1

            if len(path_edges) >= 1 and self.entities[cur]["etype"] == target_type:
                pkey = tuple(nodes)
                if pkey not in seen_paths:
                    seen_paths.add(pkey)
                    cand = self._score_complete_path(
                        nodes, path_edges, query_vec, query_text, preferred_relations, params, use_calibration, "A*", expanded
                    )
                    results.append(cand)
                if len(results) >= params.beam_top_k * 3:
                    break

            if len(path_edges) >= params.max_hops:
                continue

            for edge in self.adj.get(cur, []):
                nxt = edge["target"]
                if nxt in nodes:
                    continue
                # Cost g: negative log confidence + semantic mismatch + hop step
                edge_align = self._edge_alignment(edge, query_vec, query_text, preferred_relations, use_calibration)
                step_cost = (
                    params.w_conf * (-math.log(max(float(edge["confidence"]), 0.05)))
                    + params.w_sem * max(0.0, 1.1 - edge_align)
                    + params.w_struct * 0.25
                )
                new_g = g_val + step_cost
                new_f = new_g + heuristic(nxt, len(path_edges) + 1)
                counter += 1
                heapq.heappush(pq, (new_f, counter, new_g, nodes + [nxt], path_edges + [edge]))

        results.sort(key=lambda x: x.raw_score, reverse=True)
        return results[: params.beam_top_k]

    def mcts_search(
        self,
        start_entity: str,
        target_type: str,
        query_text: str,
        preferred_relations: Optional[List[str]] = None,
        params: Optional[SearchParams] = None,
        use_calibration: bool = False,
        seed: int = 2026,
    ) -> List[CandidatePath]:
        """PUCT Monte Carlo Tree Search for exploratory multi-hop path discovery."""
        params = params or SearchParams()
        query_vec = self.emb.encode_text(query_text)
        rng = np.random.default_rng(seed)

        class TreeNode:
            __slots__ = ("nodes", "edges", "parent", "prior", "visits", "value_sum", "children")

            def __init__(self, nodes: List[str], edges: List[Dict], parent=None, prior: float = 1.0):
                self.nodes = nodes
                self.edges = edges
                self.parent = parent
                self.prior = prior
                self.visits = 0
                self.value_sum = 0.0
                self.children: List["TreeNode"] = []

            @property
            def q_val(self) -> float:
                return self.value_sum / self.visits if self.visits > 0 else 0.0

        root = TreeNode([start_entity], [], None, 1.0)
        found: Dict[Tuple[str, ...], CandidatePath] = {}
        expanded = 0

        def expand(tn: TreeNode) -> None:
            nonlocal expanded
            cur = tn.nodes[-1]
            if len(tn.edges) >= params.max_hops:
                return
            out_edges = [e for e in self.adj.get(cur, []) if e["target"] not in tn.nodes]
            if not out_edges:
                return
            priors = []
            for e in out_edges:
                al = self._edge_alignment(e, query_vec, query_text, preferred_relations, use_calibration)
                p = math.exp((params.w_sem * al + params.w_conf * float(e["confidence"])) * 2.2)
                priors.append(p)
            p_sum = sum(priors) + 1e-12
            for e, p in zip(out_edges, priors):
                child = TreeNode(tn.nodes + [e["target"]], tn.edges + [e], tn, prior=p / p_sum)
                tn.children.append(child)
                expanded += 1

        def rollout(tn: TreeNode) -> float:
            nodes = list(tn.nodes)
            edges = list(tn.edges)
            cur = nodes[-1]
            best_reward = 0.05
            while len(edges) <= params.max_hops:
                if len(edges) >= 1 and self.entities[cur]["etype"] == target_type:
                    cand = self._score_complete_path(
                        list(nodes), list(edges), query_vec, query_text, preferred_relations, params, use_calibration, "MCTS", expanded
                    )
                    pkey = tuple(nodes)
                    if pkey not in found or cand.raw_score > found[pkey].raw_score:
                        found[pkey] = cand
                    if cand.raw_score > best_reward:
                        best_reward = cand.raw_score
                if len(edges) >= params.max_hops:
                    break
                out_edges = [e for e in self.adj.get(cur, []) if e["target"] not in nodes]
                if not out_edges:
                    break
                weights = []
                for e in out_edges:
                    al = self._edge_alignment(e, query_vec, query_text, preferred_relations, use_calibration)
                    w = max(0.05, params.w_sem * al + params.w_conf * float(e["confidence"]))
                    weights.append(w)
                probs = np.array(weights, dtype=np.float64)
                probs /= np.sum(probs)
                pick = int(rng.choice(len(out_edges), p=probs))
                e = out_edges[pick]
                nodes.append(e["target"])
                edges.append(e)
                cur = e["target"]
            return best_reward

        for _ in range(params.mcts_rollouts):
            node = root
            # 1. Selection via PUCT
            while node.children:
                sqrt_n = math.sqrt(max(1, node.visits))
                best_child = max(
                    node.children,
                    key=lambda ch: ch.q_val + params.c_puct * ch.prior * sqrt_n / (1.0 + ch.visits),
                )
                node = best_child
                if len(node.edges) >= 1 and self.entities[node.nodes[-1]]["etype"] == target_type:
                    break
            # 2. Expansion
            if not node.children and not (
                len(node.edges) >= 1 and self.entities[node.nodes[-1]]["etype"] == target_type
            ):
                expand(node)
                if node.children:
                    node = max(node.children, key=lambda ch: ch.prior)
            # 3. Rollout / Evaluation
            reward = rollout(node)
            # 4. Backpropagation
            cur_n = node
            while cur_n is not None:
                cur_n.visits += 1
                cur_n.value_sum += reward
                cur_n = cur_n.parent

        results = sorted(found.values(), key=lambda x: x.raw_score, reverse=True)
        return results[: params.beam_top_k]

    def hybrid_search(
        self,
        start_entity: str,
        target_type: str,
        query_text: str,
        preferred_relations: Optional[List[str]] = None,
        params: Optional[SearchParams] = None,
        use_calibration: bool = True,
        seed: int = 2026,
    ) -> List[CandidatePath]:
        """
        Hybrid A* + MCTS Fusion:
          - Stage 1: A* harvests high-precision semantic-structural backbone paths.
          - Stage 2: MCTS explores high-uncertainty & long-tail bridge paths.
          - Stage 3: Deduplicates and fuses consensus bonus when both search paradigms agree.
        """
        params = params or SearchParams()
        astar_paths = self.astar_search(
            start_entity, target_type, query_text, preferred_relations, params, use_calibration
        )
        mcts_paths = self.mcts_search(
            start_entity, target_type, query_text, preferred_relations, params, use_calibration, seed=seed
        )

        merged: Dict[Tuple[str, ...], CandidatePath] = {}
        for p in astar_paths:
            merged[tuple(p.nodes)] = p
        for p in mcts_paths:
            key = tuple(p.nodes)
            if key in merged:
                existing = merged[key]
                # Cross-paradigm consensus boost weighted by confidence & semantic fidelity
                bonus = 0.04 * existing.confidence_score * min(1.0, existing.semantic_score)
                existing.raw_score = max(existing.raw_score, p.raw_score) + bonus
                existing.source_algo = "Hybrid(A*∩MCTS)"
                existing.expanded_nodes += p.expanded_nodes
            else:
                p.source_algo = "Hybrid(MCTS)"
                merged[key] = p

        fused = sorted(merged.values(), key=lambda x: x.raw_score, reverse=True)
        return fused[: params.beam_top_k]
