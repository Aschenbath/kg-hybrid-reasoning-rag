# AgriAI-Reasoner · 基于混合启发式搜索与特征校准的知识图谱多跳推理系统

> 华南农业大学 2026 秋季学期《人工智能》期末课程论文配套开源系统与完整实验代码  
> 作者：温文辉（软工R5） · 指导教师：王美华 副教授

[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![Pure CPU](https://img.shields.io/badge/Runtime-Pure%20CPU%20(~8.5ms)-0f766e.svg)](#实验结果)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](#)

## 项目简介

**AgriAI-Reasoner** 面向知识图谱多跳推理中的**路径搜索效率低、长尾小样本实体特征偏移、知识噪声诱发幻觉**三大核心瓶颈，构建了一套集算法内核、基准评测与前后端可视化交互于一体的闭环系统：

1. **AgriAI-KG 跨领域农情知识图谱基准**：包含 **152 个实体**（8 大本体类别，含 **44 个长尾小样本实体**）、**325 条带权有向证据边**（含 **34 条噪声干扰边** 与 **8 条领域硬冲突约束**）及 **80 题多跳推理评测集**（严格划分为 30 题验证集与 50 题留出测试集，覆盖 2–4 跳与对抗幻觉诱饵）。
2. **小样本特征分布校准（Few-Shot Distribution Calibration, DC）**：借用高资源基类均值与方差统计量，融合 1-hop 图结构邻域锚定与协方差收缩正则，将 44 个长尾实体平均语义余弦对齐度由 `0.1741` 提升至 `0.6321`（`+0.4580`）。
3. **混合 A\* + PUCT-MCTS 多跳路径搜索引擎**：阶段一由 A* 进行语义-结构-置信度启发剪枝，阶段二由 PUCT-MCTS 探索深层稀疏长尾支路，阶段三进行跨范式共识融合（`A* ∩ MCTS`）。
4. **遗传算法（GA）多目标联合参数优化**：在独立验证集上对 6 维实数超参数染色体 `[w_sem, w_struct, w_conf, c_puct, lambda_cal, tau_abstain]` 执行锦标赛选择、BLX-α 算术交叉、自适应高斯变异与精英保留。
5. **对比式检索增强与幻觉抑制（Contrastive RAG & Guard）**：基于池规模不变的 InfoNCE 边际打分与硬冲突双重阻断闸门，并支持可插拔 OpenAI 兼容大模型 API（离线无密钥时自动回退至确定性证据忠实解释器）。
6. **前后端交互式科研工作台**：支持 SVG 实时多跳子图路径高亮、六算法同题横向对比、GA 进化现场重跑与测试集一键消融评测。

![系统整体框架](experiments/figures/fig1_architecture.png)

## 独立测试集核心实验结果（50 题，纯 CPU）

| 方法变体 | Hits@1 (%) | Hits@3 (%) | Path F1 (%) | 长尾 Tail@1 (%) | 幻觉率 (%) ↓ | 拒答 F1 (%) | 平均耗时 (ms) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BFS Baseline | 50.0 | 90.0 | 67.4 | 43.3 | 50.0 | 0.0 | 0.90 |
| A* Only | 97.5 | 97.5 | 95.3 | 96.7 | 20.0 | 0.0 | 1.76 |
| MCTS Only | 97.5 | 100.0 | 95.6 | 96.7 | 20.0 | 0.0 | 5.91 |
| Hybrid A*+MCTS | 97.5 | 100.0 | 95.6 | 96.7 | 20.0 | 0.0 | 7.45 |
| Hybrid + Few-Shot Cal | 100.0 | 100.0 | 96.9 | 100.0 | 20.0 | 0.0 | 7.58 |
| **Full Framework (Ours)** | **100.0** | **100.0** | **97.4** | **100.0** | **2.0** | **94.7** | **8.47** |

![消融对比结果](experiments/figures/fig2_ablation_comparison.png)

## 系统界面实拍

![实时多跳推理与路径高亮](experiments/figures/fig5_system_ui.png)

![对抗诱饵冲突检测与幻觉阻断](experiments/figures/fig5b_hallucination_guard.png)

## 快速启动

### 1. 安装依赖（仅需 NumPy，纯 CPU 运行）

```bash
pip install -r requirements.txt
```

### 2. 启动前后端交互式 Web 工作台

```bash
python server.py --port 18650
```

浏览器访问 `http://127.0.0.1:18650/` 即可体验多跳推理子图高亮、六算法同题对比、遗传算法进化与消融评测看板。

> 可选在线大模型语义引导：如需接入 OpenAI 兼容 API 生成解释，可在启动前设置环境变量 `LLM_API_BASE`、`LLM_API_KEY` 与 `LLM_MODEL`；未配置时系统默认以 100% 离线确定性证据忠实模式运行。

### 3. 一键复现全部实验

```bash
python experiments/run_experiments.py
```

结果将自动写入 `experiments/results.json`。

## 仓库目录结构

```text
kg-hybrid-reasoning-rag/
├── core/
│   ├── embeddings.py          # 语义编码与小样本特征分布校准 (Distribution Calibration)
│   ├── search.py              # BFS / A* / PUCT-MCTS / Hybrid A*+MCTS 混合搜索引擎
│   ├── ga_optimizer.py        # 实数编码遗传算法 (GA) 多目标联合优化与评测器
│   ├── contrastive_rag.py     # 池规模不变 InfoNCE 对比式检索与幻觉阻断 (+ 可插拔 LLM 引导)
│   └── pipeline.py            # 统一推理编排管线与自然语言实体/类型解析
├── data/
│   ├── kg_builder.py          # AgriAI-KG 图谱与 80 题评测基准构造脚本
│   ├── agri_ai_kg.json        # 生成的知识图谱 JSON 数据
│   └── benchmark_queries.json # 验证集 (30) 与测试集 (50) 评测基准
├── experiments/
│   ├── run_experiments.py     # 完整 GA 进化、六变体消融与噪声敏感性实验入口
│   ├── generate_figures.py    # 论文高分辨率矢量图表生成脚本
│   ├── record_demo.py         # 系统运行 DEMO 录制脚本
│   ├── results.json           # 真实可复现实验原始指标
│   └── figures/               # 论文插图与系统实拍截图
├── web/
│   ├── index.html             # 科研工作台前端页面
│   ├── styles.css             # 界面样式
│   └── app.js                 # SVG 子图渲染、对比看板与 API 交互逻辑
├── server.py                  # REST API 与静态资源服务入口
└── requirements.txt
```
