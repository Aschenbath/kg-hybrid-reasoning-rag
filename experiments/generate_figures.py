"""
Generate 4 publication-grade high-DPI figures directly from experiments/results.json
using headless Playwright Chromium SVG rendering (flawless Chinese+English academic typography).
"""

from __future__ import annotations

import json
import os
import sys
from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP_DIR = os.path.join(ROOT, "experiments")
FIG_DIR = os.path.join(EXP_DIR, "figures")


def render_html_to_png(page, html: str, out_path: str, width: int, height: int) -> None:
    page.set_viewport_size({"width": width, "height": height})
    page.set_content(html, wait_until="load")
    page.screenshot(path=out_path, full_page=False)
    print(f"Generated figure: {out_path}")


def build_fig1_architecture(stats: dict) -> str:
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    body {{ margin:0; background:#ffffff; font-family:"Microsoft YaHei","PingFang SC","Segoe UI",sans-serif; color:#0f172a; }}
    .wrap {{ width:1260px; height:640px; padding:24px 28px; box-sizing:border-box; }}
    .title {{ text-align:center; font-size:20px; font-weight:700; margin-bottom:14px; color:#0f172a; }}
    svg {{ width:100%; height:560px; }}
    </style></head><body><div class="wrap">
    <div class="title">AgriAI-Reasoner 混合启发式搜索、特征分布校准与对比式检索增强整体框架</div>
    <svg viewBox="0 0 1200 540" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
        </marker>
        <marker id="arr-teal" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#0f766e"/>
        </marker>
        <marker id="arr-purple" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#6d28d9"/>
        </marker>
      </defs>

      <!-- Stage 1: Knowledge Base & Input -->
      <rect x="18" y="34" width="235" height="225" rx="12" fill="#f0fdfa" stroke="#0f766e" stroke-width="2"/>
      <text x="135" y="64" text-anchor="middle" font-size="15" font-weight="700" fill="#115e59">① 多域农情知识图谱层</text>
      <text x="135" y="84" text-anchor="middle" font-size="12" fill="#475569">AgriAI-KG ({stats['num_entities']}实体 / {stats['num_edges']}边)</text>
      <rect x="34" y="100" width="203" height="44" rx="7" fill="#ffffff" stroke="#99f6e4"/>
      <text x="135" y="119" text-anchor="middle" font-size="12.5" font-weight="600">8类本体与带权证据边</text>
      <text x="135" y="136" text-anchor="middle" font-size="11" fill="#64748b">作物·病害·症状·传感·AI·防治·平台</text>
      <rect x="34" y="154" width="203" height="42" rx="7" fill="#fffbeb" stroke="#fcd34d"/>
      <text x="135" y="172" text-anchor="middle" font-size="12.5" font-weight="600" fill="#92400e">{stats['num_tail_entities']}个小样本长尾实体</text>
      <text x="135" y="189" text-anchor="middle" font-size="11" fill="#b45309">低频稀缺标注 · 易发生特征偏移</text>
      <rect x="34" y="206" width="203" height="38" rx="7" fill="#fef2f2" stroke="#fca5a5"/>
      <text x="135" y="229" text-anchor="middle" font-size="12" font-weight="600" fill="#b91c1c">{stats['num_distractor_edges']}噪声伪边 + {stats['num_conflict_edges']}硬冲突约束</text>

      <!-- Stage 2: Few-Shot Distribution Calibration -->
      <rect x="18" y="294" width="235" height="220" rx="12" fill="#eff6ff" stroke="#2563eb" stroke-width="2"/>
      <text x="135" y="324" text-anchor="middle" font-size="15" font-weight="700" fill="#1e40af">② 小样本特征分布校准</text>
      <text x="135" y="344" text-anchor="middle" font-size="12" fill="#475569">Distribution Calibration (DC)</text>
      <rect x="34" y="360" width="203" height="44" rx="7" fill="#ffffff" stroke="#bfdbfe"/>
      <text x="135" y="379" text-anchor="middle" font-size="12" font-weight="600">Top-K 基类均值与协方差迁移</text>
      <text x="135" y="396" text-anchor="middle" font-size="11" fill="#475569">μ̃ = (1-λ)x + λ(Σαᵢμᵢ + γh̄_N)</text>
      <rect x="34" y="414" width="203" height="40" rx="7" fill="#ffffff" stroke="#bfdbfe"/>
      <text x="135" y="438" text-anchor="middle" font-size="12" font-weight="600">1-hop 邻域结构锚定 + 收缩正则</text>
      <rect x="34" y="464" width="203" height="36" rx="7" fill="#dbeafe" stroke="#93c5fd"/>
      <text x="135" y="486" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">抑制长尾漂移 · 提升语义对齐</text>

      <!-- Arrow 1 -> 2 -->
      <line x1="135" y1="259" x2="135" y2="290" stroke="#0f766e" stroke-width="2.2" marker-end="url(#arr-teal)"/>

      <!-- Stage 3: Hybrid A* + MCTS Search -->
      <rect x="305" y="34" width="320" height="295" rx="12" fill="#f8fafc" stroke="#1e293b" stroke-width="2"/>
      <text x="465" y="64" text-anchor="middle" font-size="15.5" font-weight="700">③ 混合启发式多跳路径搜索引擎</text>
      <text x="465" y="84" text-anchor="middle" font-size="12" fill="#475569">Hybrid A* + UCT-MCTS Path Search</text>

      <rect x="325" y="102" width="280" height="84" rx="8" fill="#ffffff" stroke="#0f766e" stroke-width="1.6"/>
      <text x="465" y="124" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f766e">阶段一：A* 确定性启发式主干搜索</text>
      <text x="465" y="145" text-anchor="middle" font-size="11.5" fill="#334155">f(v) = g(v) + h(v)，联合语义余弦、边置信度</text>
      <text x="465" y="164" text-anchor="middle" font-size="11.5" fill="#334155">负对数代价与类型最短跳下界估计，快速剪枝</text>

      <rect x="325" y="200" width="280" height="84" rx="8" fill="#ffffff" stroke="#2563eb" stroke-width="1.6"/>
      <text x="465" y="222" text-anchor="middle" font-size="13.5" font-weight="700" fill="#1d4ed8">阶段二：PUCT-MCTS 概率蒙特卡洛探索</text>
      <text x="465" y="243" text-anchor="middle" font-size="10.5" fill="#334155">Selection(PUCT) → Expansion → Rollout → Backprop</text>
      <text x="465" y="262" text-anchor="middle" font-size="11.5" fill="#334155">突破高分支枢纽陷阱，发掘隐蔽 3–4 跳长尾路径</text>

      <text x="465" y="312" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">阶段三：跨范式共识融合（A* ∩ MCTS 置信加权）</text>

      <!-- Stage 4: Genetic Algorithm Optimizer -->
      <rect x="305" y="364" width="320" height="150" rx="12" fill="#f5f3ff" stroke="#7c3aed" stroke-width="2"/>
      <text x="465" y="393" text-anchor="middle" font-size="15" font-weight="700" fill="#5b21b6">④ 遗传算法（GA）多目标联合优化</text>
      <text x="465" y="415" text-anchor="middle" font-size="10.8" fill="#4c1d95">染色体 θ = [w_sem, w_struct, w_conf, c_puct, λ_cal, τ_abstain]</text>
      <rect x="320" y="428" width="290" height="70" rx="8" fill="#ffffff" stroke="#c4b5fd"/>
      <text x="465" y="449" text-anchor="middle" font-size="10.8" font-weight="600">锦标赛选择 · BLX-α 算术交叉 · 自适应高斯变异 · 精英保留</text>
      <text x="465" y="470" text-anchor="middle" font-size="11.5" fill="#475569">仅在独立验证集（30题）进化多目标联合适应度</text>
      <text x="465" y="488" text-anchor="middle" font-size="11.5" fill="#6d28d9">联合平衡 Hits@1、Path F1、长尾召回与幻觉抑制</text>

      <!-- Arrows into Hybrid & GA -->
      <path d="M 253 150 L 301 150" stroke="#334155" stroke-width="2.2" marker-end="url(#arr)"/>
      <path d="M 253 395 L 280 395 L 280 240 L 301 240" fill="none" stroke="#2563eb" stroke-width="2.2" marker-end="url(#arr)"/>
      <line x1="465" y1="364" x2="465" y2="333" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#arr-purple)"/>
      <path d="M 305 445 L 257 445" fill="none" stroke="#7c3aed" stroke-width="1.8" stroke-dasharray="5 3" marker-end="url(#arr-purple)"/>

      <!-- Stage 5: Contrastive RAG & Hallucination Guard -->
      <rect x="678" y="34" width="265" height="315" rx="12" fill="#fef2f2" stroke="#dc2626" stroke-width="2"/>
      <text x="810" y="64" text-anchor="middle" font-size="15" font-weight="700" fill="#991b1b">⑤ 对比式检索增强与幻觉抑制</text>
      <text x="810" y="84" text-anchor="middle" font-size="12" fill="#7f1d1d">Contrastive RAG &amp; Guard</text>

      <rect x="696" y="102" width="229" height="62" rx="8" fill="#ffffff" stroke="#fecaca"/>
      <text x="810" y="123" text-anchor="middle" font-size="12.5" font-weight="700">正/负证据池划分</text>
      <text x="810" y="143" text-anchor="middle" font-size="11.5" fill="#475569">分离高可信证据链 P⁺ 与</text>
      <text x="810" y="158" text-anchor="middle" font-size="11.5" fill="#475569">低置信噪声/硬冲突路径 P⁻</text>

      <rect x="696" y="176" width="229" height="68" rx="8" fill="#ffffff" stroke="#fecaca"/>
      <text x="810" y="197" text-anchor="middle" font-size="12.5" font-weight="700">InfoNCE 对比边际打分</text>
      <text x="810" y="218" text-anchor="middle" font-size="10.2" fill="#334155">S_con = exp(s⁺/τ) / [exp(s⁺/τ) + exp(s⁻_max/τ)]</text>
      <text x="810" y="236" text-anchor="middle" font-size="11" fill="#64748b">池规模不变性 · 抗多噪声干扰</text>

      <rect x="696" y="256" width="229" height="76" rx="8" fill="#fee2e2" stroke="#f87171"/>
      <text x="810" y="278" text-anchor="middle" font-size="12.5" font-weight="700" fill="#991b1b">双重风险拦截与自适应拒答</text>
      <text x="810" y="298" text-anchor="middle" font-size="11.5" fill="#7f1d1d">· 触发硬冲突约束 → 立即阻断</text>
      <text x="810" y="317" text-anchor="middle" font-size="11.5" fill="#7f1d1d">· S_con &lt; τ_abstain → 证据不足拒答</text>

      <!-- Stage 5b: LLM Semantic Guide -->
      <rect x="678" y="376" width="265" height="138" rx="12" fill="#ecfdf5" stroke="#059669" stroke-width="2"/>
      <text x="810" y="406" text-anchor="middle" font-size="15" font-weight="700" fill="#065f46">⑥ 可插拔大模型语义引导</text>
      <text x="810" y="428" text-anchor="middle" font-size="12" fill="#047857">LLM Semantic Guide &amp; Grounded NLG</text>
      <text x="810" y="454" text-anchor="middle" font-size="11.5" fill="#334155">· 支持 OpenAI 兼容 API 在线重排生成</text>
      <text x="810" y="476" text-anchor="middle" font-size="11.5" fill="#334155">· 内置离线确定性证据忠实解释器</text>
      <text x="810" y="498" text-anchor="middle" font-size="11.5" fill="#047857" font-weight="600">严格受控于正向路径 · 杜绝无据编造</text>

      <!-- Arrow 3 -> 5 & 5 -> 6 -->
      <line x1="625" y1="185" x2="674" y2="185" stroke="#334155" stroke-width="2.2" marker-end="url(#arr)"/>
      <line x1="810" y1="349" x2="810" y2="372" stroke="#059669" stroke-width="2.2" marker-end="url(#arr-teal)"/>

      <!-- Stage 7: Full-Stack Web & Edge Output -->
      <rect x="985" y="94" width="198" height="350" rx="12" fill="#0f172a" stroke="#0f172a" stroke-width="2"/>
      <text x="1084" y="130" text-anchor="middle" font-size="15.5" font-weight="700" fill="#5eead4">前后端交互系统</text>
      <text x="1084" y="152" text-anchor="middle" font-size="12" fill="#cbd5e1">REST API + Web UI</text>

      <rect x="1003" y="176" width="162" height="58" rx="8" fill="#1e293b" stroke="#334155"/>
      <text x="1084" y="200" text-anchor="middle" font-size="12.5" font-weight="700" fill="#f8fafc">SVG 路径实时高亮</text>
      <text x="1084" y="220" text-anchor="middle" font-size="11" fill="#94a3b8">正向链 / 冲突边可视化</text>

      <rect x="1003" y="248" width="162" height="58" rx="8" fill="#1e293b" stroke="#334155"/>
      <text x="1084" y="272" text-anchor="middle" font-size="12.5" font-weight="700" fill="#f8fafc">GA 进化与消融看板</text>
      <text x="1084" y="292" text-anchor="middle" font-size="11" fill="#94a3b8">一键六算法同题对比</text>

      <rect x="1003" y="320" width="162" height="58" rx="8" fill="#1e293b" stroke="#334155"/>
      <text x="1084" y="344" text-anchor="middle" font-size="12.5" font-weight="700" fill="#f8fafc">农情精准处方输出</text>
      <text x="1084" y="364" text-anchor="middle" font-size="11" fill="#94a3b8">数字孪生 · 边缘端赋能</text>

      <text x="1084" y="416" text-anchor="middle" font-size="11.5" fill="#5eead4" font-weight="600">单次推理延迟 ≈ 6 ms</text>

      <!-- Arrow 5/6 -> 7 -->
      <path d="M 943 220 L 981 220" stroke="#334155" stroke-width="2.2" marker-end="url(#arr)"/>
      <path d="M 943 420 L 964 420 L 964 310 L 981 310" fill="none" stroke="#059669" stroke-width="2.2" marker-end="url(#arr-teal)"/>
    </svg>
    </div></body></html>"""


def build_fig2_ablation(methods: list) -> str:
    W1, H1 = 620, 400
    pad = {"l": 56, "r": 20, "t": 44, "b": 88}
    yS = lambda v: H1 - pad["b"] - (v / 100.0) * (H1 - pad["t"] - pad["b"])

    # Left SVG: Hits@1, Path F1, Tail Hits@1
    gW = (W1 - pad["l"] - pad["r"]) / len(methods)
    left_bars = ""
    for v in (0, 20, 40, 60, 80, 100):
        y = yS(v)
        left_bars += f'<line x1="{pad["l"]}" y1="{y}" x2="{W1-pad["r"]}" y2="{y}" stroke="#e2e8f0" stroke-dasharray="3 3"/>'
        left_bars += f'<text x="{pad["l"]-8}" y="{y+4}" text-anchor="end" font-size="12" fill="#475569">{v}%</text>'

    short_labels = {
        "BFS Baseline": "BFS\n基线",
        "A* Only": "A*\n单搜索",
        "MCTS Only": "MCTS\n单搜索",
        "Hybrid A*+MCTS": "Hybrid\n混合搜索",
        "Hybrid + Few-Shot Cal": "Hybrid\n+特征校准",
        "Full Framework (Ours)": "完整框架\n(Ours)",
    }

    for i, m in enumerate(methods):
        cx = pad["l"] + i * gW + gW / 2
        bw = 20
        vals = [(m["hits_at_1"], "#0f766e"), (m["path_f1"], "#2563eb"), (m["tail_hits_at_1"], "#7c3aed")]
        for j, (val, col) in enumerate(vals):
            x = cx - 32 + j * (bw + 2)
            y = yS(val)
            h = H1 - pad["b"] - y
            left_bars += f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{max(1, h):.1f}" rx="3" fill="{col}"/>'
            left_bars += f'<text x="{x+bw/2:.1f}" y="{y-4:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="{col}">{val:.0f}</text>'
        lines = short_labels.get(m["model"], m["model"]).split("\n")
        for li, ln in enumerate(lines):
            fw = "700" if i == len(methods) - 1 else "500"
            left_bars += f'<text x="{cx:.1f}" y="{H1-pad["b"]+20+li*16}" text-anchor="middle" font-size="12" font-weight="{fw}" fill="#0f172a">{ln}</text>'

    # Right SVG: Hallucination Rate vs Abstention F1
    right_bars = ""
    for v in (0, 20, 40, 60, 80, 100):
        y = yS(v)
        right_bars += f'<line x1="{pad["l"]}" y1="{y}" x2="{W1-pad["r"]}" y2="{y}" stroke="#e2e8f0" stroke-dasharray="3 3"/>'
        right_bars += f'<text x="{pad["l"]-8}" y="{y+4}" text-anchor="end" font-size="12" fill="#475569">{v}%</text>'

    for i, m in enumerate(methods):
        cx = pad["l"] + i * gW + gW / 2
        bw = 26
        vals = [(m["hallucination_rate"], "#dc2626"), (m["abstention_f1"], "#059669")]
        for j, (val, col) in enumerate(vals):
            x = cx - 28 + j * (bw + 4)
            y = yS(val)
            h = H1 - pad["b"] - y
            right_bars += f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{max(2, h):.1f}" rx="3" fill="{col}"/>'
            right_bars += f'<text x="{x+bw/2:.1f}" y="{y-5:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{col}">{val:.1f}</text>'
        lines = short_labels.get(m["model"], m["model"]).split("\n")
        for li, ln in enumerate(lines):
            fw = "700" if i == len(methods) - 1 else "500"
            right_bars += f'<text x="{cx:.1f}" y="{H1-pad["b"]+20+li*16}" text-anchor="middle" font-size="12" font-weight="{fw}" fill="#0f172a">{ln}</text>'

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    body {{ margin:0; background:#ffffff; font-family:"Microsoft YaHei","PingFang SC",sans-serif; color:#0f172a; }}
    .wrap {{ width:1280px; height:490px; padding:18px 22px; box-sizing:border-box; }}
    .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:18px; }}
    .panel {{ border:1px solid #e2e8f0; border-radius:10px; padding:12px; background:#fcfdff; }}
    .ptitle {{ text-align:center; font-size:15px; font-weight:700; margin-bottom:6px; }}
    </style></head><body><div class="wrap">
    <div class="grid">
      <div class="panel">
        <div class="ptitle">(a) 独立测试集多跳推理准确度与长尾召回对比 (%)</div>
        <svg viewBox="0 0 {W1} {H1}" width="100%">
          {left_bars}
          <line x1="{pad['l']}" y1="{H1-pad['b']}" x2="{W1-pad['r']}" y2="{H1-pad['b']}" stroke="#64748b"/>
          <line x1="{pad['l']}" y1="{pad['t']}" x2="{pad['l']}" y2="{H1-pad['b']}" stroke="#64748b"/>
          <g transform="translate(135, 10)">
            <rect x="0" y="0" width="13" height="13" rx="2" fill="#0f766e"/><text x="18" y="11" font-size="12.5" font-weight="600">Hits@1 ↑</text>
            <rect x="105" y="0" width="13" height="13" rx="2" fill="#2563eb"/><text x="123" y="11" font-size="12.5" font-weight="600">Path F1 ↑</text>
            <rect x="215" y="0" width="13" height="13" rx="2" fill="#7c3aed"/><text x="233" y="11" font-size="12.5" font-weight="600">长尾 Tail Hits@1 ↑</text>
          </g>
        </svg>
      </div>
      <div class="panel">
        <div class="ptitle">(b) 幻觉率与对抗风险拒答 F1 对比 (%)</div>
        <svg viewBox="0 0 {W1} {H1}" width="100%">
          {right_bars}
          <line x1="{pad['l']}" y1="{H1-pad['b']}" x2="{W1-pad['r']}" y2="{H1-pad['b']}" stroke="#64748b"/>
          <line x1="{pad['l']}" y1="{pad['t']}" x2="{pad['l']}" y2="{H1-pad['b']}" stroke="#64748b"/>
          <g transform="translate(160, 10)">
            <rect x="0" y="0" width="13" height="13" rx="2" fill="#dc2626"/><text x="18" y="11" font-size="12.5" font-weight="600">幻觉率 Hallucination Rate ↓</text>
            <rect x="215" y="0" width="13" height="13" rx="2" fill="#059669"/><text x="233" y="11" font-size="12.5" font-weight="600">拒答 Abstention F1 ↑</text>
          </g>
        </svg>
      </div>
    </div></div></body></html>"""


def build_fig3_ga(ga: dict) -> str:
    hist = ga["history"]
    bp = ga["best_params"]
    W, H = 820, 420
    pad = {"l": 64, "r": 26, "t": 36, "b": 54}
    vals = [x for h in hist for x in (h["best_fitness"], h["mean_fitness"], h["worst_fitness"])]
    y_min = int(min(vals) - 2)
    y_max = int(max(vals) + 2)
    xS = lambda g: pad["l"] + (g - 1) / max(1, len(hist) - 1) * (W - pad["l"] - pad["r"])
    yS = lambda v: H - pad["b"] - (v - y_min) / max(1e-6, y_max - y_min) * (H - pad["t"] - pad["b"])

    grid = ""
    for i in range(6):
        v = y_min + (y_max - y_min) * i / 5.0
        y = yS(v)
        grid += f'<line x1="{pad["l"]}" y1="{y:.1f}" x2="{W-pad["r"]}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3 3"/>'
        grid += f'<text x="{pad["l"]-10}" y="{y+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{v:.1f}</text>'

    for h in hist:
        if h["generation"] in (1, 5, 10, 15, 20):
            x = xS(h["generation"])
            grid += f'<text x="{x:.1f}" y="{H-pad["b"]+20}" text-anchor="middle" font-size="12" fill="#334155">第{h["generation"]}代</text>'

    lp = lambda k: " ".join(
        f"{'M' if i == 0 else 'L'} {xS(h['generation']):.1f} {yS(h[k]):.1f}" for i, h in enumerate(hist)
    )
    dots = "".join(
        f'<circle cx="{xS(h["generation"]):.1f}" cy="{yS(h["best_fitness"]):.1f}" r="4" fill="#0f766e"/>'
        for h in hist
    )

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    body {{ margin:0; background:#ffffff; font-family:"Microsoft YaHei","PingFang SC",sans-serif; color:#0f172a; }}
    .wrap {{ width:1200px; height:470px; padding:18px 24px; box-sizing:border-box; display:grid; grid-template-columns:830px 1fr; gap:20px; align-items:center; }}
    .box {{ border:1px solid #e2e8f0; border-radius:10px; padding:14px; background:#fcfdff; }}
    .card-p {{ border:1px solid #cbd5e1; border-radius:10px; padding:16px; background:#f8fafc; }}
    .card-p h3 {{ margin:0 0 12px; font-size:15px; color:#0f766e; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    td {{ padding:8px 6px; border-bottom:1px solid #e2e8f0; }}
    td.val {{ font-family:Consolas,monospace; font-weight:700; text-align:right; color:#0f172a; }}
    .meta {{ margin-top:12px; font-size:12px; color:#475569; line-height:1.65; }}
    </style></head><body><div class="wrap">
      <div class="box">
        <div style="text-align:center;font-size:15.5px;font-weight:700;margin-bottom:4px;">遗传算法（GA）验证集联合适应度 20 代进化收敛曲线</div>
        <svg viewBox="0 0 {W} {H}" width="100%">
          {grid}
          <line x1="{pad['l']}" y1="{H-pad['b']}" x2="{W-pad['r']}" y2="{H-pad['b']}" stroke="#64748b"/>
          <line x1="{pad['l']}" y1="{pad['t']}" x2="{pad['l']}" y2="{H-pad['b']}" stroke="#64748b"/>
          <path d="{lp('worst_fitness')}" fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="5 4"/>
          <path d="{lp('mean_fitness')}" fill="none" stroke="#2563eb" stroke-width="2.6"/>
          <path d="{lp('best_fitness')}" fill="none" stroke="#0f766e" stroke-width="3.2"/>
          {dots}
          <text x="{W/2}" y="{H-10}" text-anchor="middle" font-size="13" fill="#334155">进化代数 (Generation, Pop=16, Elitism=2)</text>
          <text x="18" y="{H/2}" text-anchor="middle" font-size="13" fill="#334155" transform="rotate(-90 18 {H/2})">验证集多目标联合适应度 (Fitness)</text>
          <g transform="translate(460, 12)">
            <line x1="0" y1="7" x2="22" y2="7" stroke="#0f766e" stroke-width="3.2"/><text x="28" y="11" font-size="12" font-weight="600">全局最优</text>
            <line x1="98" y1="7" x2="120" y2="7" stroke="#2563eb" stroke-width="2.6"/><text x="126" y="11" font-size="12" font-weight="600">种群均值</text>
            <line x1="196" y1="7" x2="218" y2="7" stroke="#94a3b8" stroke-width="2" stroke-dasharray="5 4"/><text x="224" y="11" font-size="12" fill="#475569">种群最差</text>
          </g>
        </svg>
      </div>
      <div class="card-p">
        <h3>GA 进化最优超参数 θ*</h3>
        <table>
          <tr><td>语义启发权重 w_sem</td><td class="val">{bp['w_sem']:.4f}</td></tr>
          <tr><td>结构跳数权重 w_struct</td><td class="val">{bp['w_struct']:.4f}</td></tr>
          <tr><td>边置信度权重 w_conf</td><td class="val">{bp['w_conf']:.4f}</td></tr>
          <tr><td>MCTS 探索系数 c_puct</td><td class="val">{bp['c_puct']:.4f}</td></tr>
          <tr><td>分布校准系数 λ_cal</td><td class="val">{bp['lambda_cal']:.4f}</td></tr>
          <tr><td>幻觉拒答阈值 τ_abstain</td><td class="val">{bp['tau_abstain']:.4f}</td></tr>
        </table>
        <div class="meta">
          <b>最优验证适应度：</b>{ga['best_fitness']:.3f}<br/>
          <b>验证集 Hits@1：</b>{ga['best_val_metrics']['hits_at_1']:.1f}%<br/>
          <b>验证集长尾 Hits@1：</b>{ga['best_val_metrics']['tail_hits_at_1']:.1f}%<br/>
          <b>验证集幻觉率：</b>{ga['best_val_metrics']['hallucination_rate']:.2f}%<br/>
          <b>CPU 完整进化耗时：</b>{ga['elapsed_seconds']:.2f} s
        </div>
      </div>
    </div></body></html>"""


def build_fig4_hop_and_cal(methods: list, sensitivity: list) -> str:
    W, H = 610, 390
    pad = {"l": 56, "r": 22, "t": 44, "b": 64}
    yS = lambda v: H - pad["b"] - (v / 100.0) * (H - pad["t"] - pad["b"])

    # Left panel: Hop depth breakdown (BFS, A*, Hybrid+Cal, Full Framework)
    picked = [methods[0], methods[1], methods[4], methods[5]]
    colors = ["#94a3b8", "#2563eb", "#7c3aed", "#0f766e"]
    names = ["BFS基线", "A*单搜索", "Hybrid+校准", "完整框架(Ours)"]
    hops = ["2-hop", "3-hop", "4-hop"]
    gW = (W - pad["l"] - pad["r"]) / 3.0

    left_svg = ""
    for v in (0, 20, 40, 60, 80, 100):
        y = yS(v)
        left_svg += f'<line x1="{pad["l"]}" y1="{y}" x2="{W-pad["r"]}" y2="{y}" stroke="#e2e8f0" stroke-dasharray="3 3"/>'
        left_svg += f'<text x="{pad["l"]-8}" y="{y+4}" text-anchor="end" font-size="12" fill="#475569">{v}%</text>'

    for hi, hk in enumerate(hops):
        cx = pad["l"] + hi * gW + gW / 2
        bw = 26
        for mi, m in enumerate(picked):
            val = m["hop_hits_at_1"][hk]
            x = cx - 56 + mi * (bw + 3)
            y = yS(val)
            h = H - pad["b"] - y
            left_svg += f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{max(2, h):.1f}" rx="3" fill="{colors[mi]}"/>'
            left_svg += f'<text x="{x+bw/2:.1f}" y="{y-4:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{colors[mi]}">{val:.0f}</text>'
        left_svg += f'<text x="{cx:.1f}" y="{H-pad["b"]+24}" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">{hk} 推理</text>'

    # Right panel: Noise sensitivity sweep
    xS = lambda i: pad["l"] + 26 + i / max(1, len(sensitivity) - 1) * (W - pad["l"] - pad["r"] - 52)
    right_svg = ""
    for v in (0, 20, 40, 60, 80, 100):
        y = yS(v)
        right_svg += f'<line x1="{pad["l"]}" y1="{y}" x2="{W-pad["r"]}" y2="{y}" stroke="#e2e8f0" stroke-dasharray="3 3"/>'
        right_svg += f'<text x="{pad["l"]-8}" y="{y+4}" text-anchor="end" font-size="12" fill="#475569">{v}%</text>'

    p_no = " ".join(f"{'M' if i==0 else 'L'} {xS(i):.1f} {yS(d['tail_hits1_without_cal']):.1f}" for i, d in enumerate(sensitivity))
    p_yes = " ".join(f"{'M' if i==0 else 'L'} {xS(i):.1f} {yS(d['tail_hits1_with_cal']):.1f}" for i, d in enumerate(sensitivity))
    p_cos_no = " ".join(f"{'M' if i==0 else 'L'} {xS(i):.1f} {yS(d['raw_alignment']*100):.1f}" for i, d in enumerate(sensitivity))
    p_cos_yes = " ".join(f"{'M' if i==0 else 'L'} {xS(i):.1f} {yS(d['calibrated_alignment']*100):.1f}" for i, d in enumerate(sensitivity))

    right_svg += f'<path d="{p_cos_no}" fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="4 3"/>'
    right_svg += f'<path d="{p_cos_yes}" fill="none" stroke="#d97706" stroke-width="2.5"/>'
    right_svg += f'<path d="{p_no}" fill="none" stroke="#94a3b8" stroke-width="2.5" stroke-dasharray="6 4"/>'
    right_svg += f'<path d="{p_yes}" fill="none" stroke="#0f766e" stroke-width="3.2"/>'

    for i, d in enumerate(sensitivity):
        x = xS(i)
        right_svg += f'<circle cx="{x:.1f}" cy="{yS(d["tail_hits1_without_cal"]):.1f}" r="4.5" fill="#94a3b8"/>'
        right_svg += f'<circle cx="{x:.1f}" cy="{yS(d["tail_hits1_with_cal"]):.1f}" r="5" fill="#0f766e"/>'
        right_svg += f'<text x="{x:.1f}" y="{yS(d["tail_hits1_with_cal"])-9:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f766e">{d["tail_hits1_with_cal"]:.1f}%</text>'
        right_svg += f'<text x="{x:.1f}" y="{yS(d["tail_hits1_without_cal"])+17:.1f}" text-anchor="middle" font-size="10.5" fill="#64748b">{d["tail_hits1_without_cal"]:.1f}%</text>'
        right_svg += f'<text x="{x:.1f}" y="{H-pad["b"]+22}" text-anchor="middle" font-size="12" fill="#334155">σ={d["tail_noise_std"]:.2f}</text>'

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    body {{ margin:0; background:#ffffff; font-family:"Microsoft YaHei","PingFang SC",sans-serif; color:#0f172a; }}
    .wrap {{ width:1280px; height:470px; padding:18px 22px; box-sizing:border-box; }}
    .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:18px; }}
    .panel {{ border:1px solid #e2e8f0; border-radius:10px; padding:12px; background:#fcfdff; }}
    .ptitle {{ text-align:center; font-size:15px; font-weight:700; margin-bottom:6px; }}
    </style></head><body><div class="wrap">
    <div class="grid">
      <div class="panel">
        <div class="ptitle">(a) 不同推理跳数（2-hop / 3-hop / 4-hop）Hits@1 对比 (%)</div>
        <svg viewBox="0 0 {W} {H}" width="100%">
          {left_svg}
          <line x1="{pad['l']}" y1="{H-pad['b']}" x2="{W-pad['r']}" y2="{H-pad['b']}" stroke="#64748b"/>
          <line x1="{pad['l']}" y1="{pad['t']}" x2="{pad['l']}" y2="{H-pad['b']}" stroke="#64748b"/>
          <g transform="translate(88, 10)">
            <rect x="0" y="0" width="12" height="12" rx="2" fill="{colors[0]}"/><text x="16" y="10" font-size="11.5">{names[0]}</text>
            <rect x="86" y="0" width="12" height="12" rx="2" fill="{colors[1]}"/><text x="102" y="10" font-size="11.5">{names[1]}</text>
            <rect x="180" y="0" width="12" height="12" rx="2" fill="{colors[2]}"/><text x="196" y="10" font-size="11.5">{names[2]}</text>
            <rect x="292" y="0" width="12" height="12" rx="2" fill="{colors[3]}"/><text x="308" y="10" font-size="11.5" font-weight="700">{names[3]}</text>
          </g>
        </svg>
      </div>
      <div class="panel">
        <div class="ptitle">(b) 长尾小样本漂移噪声强度下的特征分布校准增益</div>
        <svg viewBox="0 0 {W} {H}" width="100%">
          {right_svg}
          <line x1="{pad['l']}" y1="{H-pad['b']}" x2="{W-pad['r']}" y2="{H-pad['b']}" stroke="#64748b"/>
          <line x1="{pad['l']}" y1="{pad['t']}" x2="{pad['l']}" y2="{H-pad['b']}" stroke="#64748b"/>
          <text x="{W/2}" y="{H-10}" text-anchor="middle" font-size="12.5" fill="#334155">小样本长尾特征观测漂移噪声标准差 (σ)</text>
          <g transform="translate(58, 10)">
            <line x1="0" y1="6" x2="18" y2="6" stroke="#0f766e" stroke-width="3.2"/><text x="22" y="10" font-size="11" font-weight="700">校准后 Tail@1</text>
            <line x1="118" y1="6" x2="136" y2="6" stroke="#94a3b8" stroke-width="2.5" stroke-dasharray="5 3"/><text x="140" y="10" font-size="11">无校准 Tail@1</text>
            <line x1="238" y1="6" x2="256" y2="6" stroke="#d97706" stroke-width="2.5"/><text x="260" y="10" font-size="11">校准后余弦对齐</text>
            <line x1="364" y1="6" x2="382" y2="6" stroke="#f59e0b" stroke-width="2" stroke-dasharray="4 3"/><text x="386" y="10" font-size="11">原始余弦对齐</text>
          </g>
        </svg>
      </div>
    </div></div></body></html>"""


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    with open(os.path.join(EXP_DIR, "results.json"), "r", encoding="utf-8") as f:
        data = json.load(f)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(device_scale_factor=2)
        page = context.new_page()

        render_html_to_png(page, build_fig1_architecture(data["dataset_stats"]), os.path.join(FIG_DIR, "fig1_architecture.png"), 1260, 640)
        render_html_to_png(page, build_fig2_ablation(data["test_benchmark"]["methods"]), os.path.join(FIG_DIR, "fig2_ablation_comparison.png"), 1280, 490)
        render_html_to_png(page, build_fig3_ga(data["ga_optimization"]), os.path.join(FIG_DIR, "fig3_ga_convergence.png"), 1200, 470)
        render_html_to_png(page, build_fig4_hop_and_cal(data["test_benchmark"]["methods"], data["calibration_sensitivity"]), os.path.join(FIG_DIR, "fig4_hop_and_calibration.png"), 1280, 470)

        browser.close()


if __name__ == "__main__":
    main()
