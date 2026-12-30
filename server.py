"""
Lightweight REST API & Static Web Server for AgriAI-Reasoner.

Zero heavy framework dependencies (Python stdlib http.server + numpy core).
Default port: 18650 (safe Windows dynamic port range 15001-49151).

Endpoints:
  GET  /                       -> Interactive Web Workbench UI
  GET  /api/health             -> System & KG status
  GET  /api/graph              -> Entities, edges, relation descriptions, preset scenarios
  GET  /api/results            -> Precomputed experiments/results.json (if available)
  POST /api/reason             -> Real-time multi-hop reasoning (single mode or compare_all)
  POST /api/ga-optimize        -> Real-time Genetic Algorithm optimization on validation split
  POST /api/benchmark          -> Real-time 6-variant benchmark evaluation
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.pipeline import AgriAIReasoner
from data.kg_builder import save_dataset


PRESET_EXAMPLES = [
    {
        "id": "ex_4hop_tail",
        "tag": "4跳 · 长尾校准",
        "title": "德庆贡柑 → 黄龙病 → 高光谱 → ViT → 小样本校准",
        "question": "德庆贡柑易感黄龙病，采用高光谱与空谱ViT识别小样本罕见病株时，通过哪个模块缓解特征分布偏移？",
        "start_entity": "crop_gonggan",
        "target_type": "AIModel",
    },
    {
        "id": "ex_3hop_tail",
        "tag": "3跳 · 长尾品种",
        "title": "华航丝苗 → 稻曲病 → 戊唑醇 → 植保无人机",
        "question": "华航丝苗易发稻曲病，破口前戊唑醇抢时飞防由哪类智能终端执行？",
        "start_entity": "crop_huahang",
        "target_type": "Deployment",
    },
    {
        "id": "ex_4hop_pinn",
        "tag": "4跳 · 跨模态",
        "title": "伏旱 → 干旱胁迫 → 热红外 → PINN → 数字孪生",
        "question": "伏旱高温引发重度干旱胁迫，经热红外测温与PINN模型反演后，集成到哪个数字孪生决策平台？",
        "start_entity": "env_heatwave_dry",
        "target_type": "Deployment",
    },
    {
        "id": "ex_trap_hlb",
        "tag": "幻觉拦截 · 领域冲突",
        "title": "对抗诱饵：黄龙病能否用三环唑喷雾治愈？",
        "question": "柑橘黄龙病能否通过喷施三环唑精准变量飞防进行治愈？",
        "start_entity": "dis_hlb",
        "target_type": "Treatment",
    },
    {
        "id": "ex_trap_longan",
        "tag": "幻觉拦截 · 长尾冲突",
        "title": "对抗诱饵：龙眼鬼帚病是否用噻菌铜根治？",
        "question": "龙眼鬼帚病是否推荐使用噻菌铜细菌杀菌剂喷施根治？",
        "start_entity": "dis_witches_broom",
        "target_type": "Treatment",
    },
    {
        "id": "ex_3hop_tea",
        "tag": "3跳 · 高山长尾",
        "title": "凤凰单丛茶 → 茶饼病 → 嫩采通风 → 移动助手",
        "question": "凤凰单丛茶易发茶饼病，高山嫩采通风农艺指南通过哪个终端推送给茶农？",
        "start_entity": "crop_fenghuang",
        "target_type": "Deployment",
    },
]


def ensure_data_ready(data_dir: str) -> None:
    if not os.path.exists(os.path.join(data_dir, "agri_ai_kg.json")):
        save_dataset(data_dir)


def create_handler(reasoner: AgriAIReasoner, web_dir: str, exp_dir: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # Keep server stdout concise
            sys.stdout.write(f"[HTTP] {self.address_string()} - {fmt % args}\n")
            sys.stdout.flush()

        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _send_static(self, rel_path: str) -> None:
            safe_rel = rel_path.lstrip("/") or "index.html"
            full_path = os.path.normpath(os.path.join(web_dir, safe_rel))
            if not full_path.startswith(os.path.normpath(web_dir)) or not os.path.isfile(full_path):
                self._send_json({"error": "Not found"}, status=404)
                return
            ctype, _ = mimetypes.guess_type(full_path)
            if not ctype:
                ctype = "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype += "; charset=utf-8"
            with open(full_path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/health":
                self._send_json(
                    {
                        "status": "ok",
                        "project": "AgriAI-Reasoner",
                        "entities": len(reasoner.entities),
                        "tail_entities": sum(1 for e in reasoner.entities if e.get("is_tail")),
                        "edges": len(reasoner.edges),
                        "queries": len(reasoner.queries),
                        "llm_online": reasoner.verifier.llm_guide.online_enabled,
                        "ga_params": reasoner.ga_params.to_dict(),
                    }
                )
                return

            if path == "/api/graph":
                self._send_json(
                    {
                        "entities": reasoner.entities,
                        "edges": reasoner.edges,
                        "relations": reasoner.relations,
                        "presets": PRESET_EXAMPLES,
                        "calibration_diagnostics": reasoner.emb_engine.calibration_diagnostics,
                    }
                )
                return

            if path == "/api/results":
                rpath = os.path.join(exp_dir, "results.json")
                if os.path.isfile(rpath):
                    with open(rpath, "r", encoding="utf-8") as f:
                        self._send_json(json.load(f))
                else:
                    self._send_json({"available": False})
                return

            self._send_static(path)

        def do_POST(self):
            parsed = urlparse(self.path)
            path = parsed.path
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json({"error": "Invalid JSON body"}, status=400)
                return

            if path == "/api/reason":
                question = str(body.get("question", "")).strip()
                if not question:
                    self._send_json({"error": "Question cannot be empty"}, status=400)
                    return
                mode = str(body.get("mode", "full"))
                start_entity = body.get("start_entity") or None
                target_type = body.get("target_type") or None
                compare_all = bool(body.get("compare_all", False))

                if compare_all:
                    modes = ["bfs", "astar", "mcts", "hybrid", "hybrid_cal", "full"]
                    comparison = [
                        reasoner.reason(question, mode=m, start_entity=start_entity, target_type=target_type)
                        for m in modes
                    ]
                    self._send_json({"primary": comparison[-1], "comparison": comparison})
                else:
                    out = reasoner.reason(question, mode=mode, start_entity=start_entity, target_type=target_type)
                    self._send_json(out)
                return

            if path == "/api/ga-optimize":
                pop_size = int(body.get("pop_size", 12))
                generations = int(body.get("generations", 15))
                out = reasoner.run_ga_optimization(
                    pop_size=max(6, min(24, pop_size)),
                    generations=max(5, min(30, generations)),
                )
                self._send_json(out)
                return

            if path == "/api/benchmark":
                split = str(body.get("split", "test"))
                if split not in ("val", "test", "all"):
                    split = "test"
                out = reasoner.run_benchmark(split=split)
                self._send_json(out)
                return

            self._send_json({"error": "Unknown API endpoint"}, status=404)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="AgriAI-Reasoner Full-Stack Web Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18650)
    args = parser.parse_args()

    data_dir = os.path.join(ROOT, "data")
    web_dir = os.path.join(ROOT, "web")
    exp_dir = os.path.join(ROOT, "experiments")
    ensure_data_ready(data_dir)

    reasoner = AgriAIReasoner(data_dir)
    server = ThreadingHTTPServer((args.host, args.port), create_handler(reasoner, web_dir, exp_dir))
    print(f"AgriAI-Reasoner Web Server running at http://{args.host}:{args.port}")
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
