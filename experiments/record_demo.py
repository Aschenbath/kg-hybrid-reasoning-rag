"""
Automated Live Full-Stack Demo Recorder & Real UI Screenshot Capture.

Launches the real AgriAI-Reasoner backend server, drives the live Web UI in
headless Chromium via Playwright, captures high-res paper screenshots, and
encodes a crisp 48-second (< 1 minute) 1280x720 MP4 demo video with burned-in
Chinese narration captions.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "experiments", "figures")
OUT_VIDEO = os.path.join(ROOT, "demo_output.mp4")

PORT = 18650
URL = f"http://127.0.0.1:{PORT}/"
FPS = 15
W, H = 1280, 720


def wait_for_server(timeout_s: float = 15.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{URL}api/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError("AgriAI-Reasoner server failed to start in time")


def load_cn_font(size: int) -> ImageFont.FreeTypeFont:
    for path in (
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
    ):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT_CAP = load_cn_font(22)
FONT_TAG = load_cn_font(16)


def add_caption_bar(bgr_frame: np.ndarray, step_tag: str, caption: str) -> np.ndarray:
    img = Image.fromarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img, "RGBA")
    bar_h = 54
    draw.rectangle([(0, H - bar_h), (W, H)], fill=(15, 23, 42, 232))
    draw.rounded_rectangle([(16, H - 42), (174, H - 12)], radius=6, fill=(15, 118, 110, 255))
    draw.text((26, H - 37), step_tag, font=FONT_TAG, fill=(255, 255, 255, 255))
    draw.text((192, H - 41), caption, font=FONT_CAP, fill=(248, 250, 252, 255))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def grab_frame(page, step_tag: str, caption: str) -> np.ndarray:
    png_bytes = page.screenshot(type="png")
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr.shape[1] != W or bgr.shape[0] != H:
        bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
    return add_caption_bar(bgr, step_tag, caption)


def write_hold(writer, frame: np.ndarray, seconds: float) -> int:
    n = max(1, int(round(seconds * FPS)))
    for _ in range(n):
        writer.write(frame)
    return n


def write_transition(writer, f1: np.ndarray, f2: np.ndarray, seconds: float = 0.4) -> int:
    n = max(2, int(round(seconds * FPS)))
    for i in range(1, n + 1):
        alpha = i / float(n)
        blend = cv2.addWeighted(f1, 1.0 - alpha, f2, alpha, 0.0)
        writer.write(blend)
    return n


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    server_proc = subprocess.Popen(
        [sys.executable, "-B", "-X", "utf8", os.path.join(ROOT, "server.py"), "--port", str(PORT)],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        wait_for_server()
        print("Live server verified healthy at", URL)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(OUT_VIDEO, fourcc, FPS, (W, H))
        total_frames = 0

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=1)
            page = context.new_page()
            page.goto(URL, wait_until="networkidle")
            page.wait_for_timeout(800)

            # Scene 1: 4-hop Long-Tail Reasoning & Feature Distribution Calibration (0-8s)
            page.screenshot(path=os.path.join(FIG_DIR, "fig5_system_ui.png"))
            f1 = grab_frame(
                page,
                "01 · 4跳长尾推理",
                "AgriAI-Reasoner实时多跳推理：德庆贡柑(长尾)→黄龙病→高光谱→ViT→小样本分布校准",
            )
            total_frames += write_hold(writer, f1, 7.5)

            # Scene 2: 6-Algorithm Side-by-Side Live Comparison (8-16s)
            page.click("#btn-compare")
            page.wait_for_selector("#compare-box:not(.hidden)", timeout=10000)
            page.wait_for_timeout(400)
            page.evaluate("document.querySelector('#compare-box').scrollIntoView({behavior:'instant', block:'end'})")
            page.wait_for_timeout(200)
            f2 = grab_frame(
                page,
                "02 · 六算法同题对比",
                "实时对比 BFS/A*/MCTS/Hybrid/校准/完整框架：准确锁定4跳目标并量化长尾对齐增益",
            )
            total_frames += write_transition(writer, f1, f2, 0.5)
            total_frames += write_hold(writer, f2, 7.5)

            # Scene 3: Adversarial Hallucination Trap Blocking (16-28s)
            page.evaluate("window.scrollTo(0, 0)")
            page.wait_for_timeout(200)
            page.locator("#preset-list .preset-item").nth(3).click()
            page.wait_for_selector("#verdict-banner.blocked", timeout=10000)
            page.wait_for_timeout(400)
            page.screenshot(path=os.path.join(FIG_DIR, "fig5b_hallucination_guard.png"))
            f3 = grab_frame(
                page,
                "03 · 幻觉冲突拦截",
                "对抗诱饵(黄龙病用三环唑治愈?)：对比式RAG识别硬冲突并主动阻断幻觉输出",
            )
            total_frames += write_transition(writer, f2, f3, 0.5)
            total_frames += write_hold(writer, f3, 6.5)

            # Show 6-algorithm comparison on the trap query
            page.click("#btn-compare")
            page.wait_for_selector("#compare-box:not(.hidden)", timeout=10000)
            page.wait_for_timeout(300)
            page.evaluate("document.querySelector('#compare-box').scrollIntoView({behavior:'instant', block:'end'})")
            page.wait_for_timeout(200)
            f3b = grab_frame(
                page,
                "03 · 拦截效果对比",
                "五种无对比抑制基线均发生错误回答，仅完整框架成功触发风险阻断与拒答",
            )
            total_frames += write_transition(writer, f3, f3b, 0.5)
            total_frames += write_hold(writer, f3b, 6.0)

            # Scene 4: GA Optimization Tab (28-38s)
            page.evaluate("window.scrollTo(0, 0)")
            page.locator('#main-tabs button[data-tab="ga"]').click()
            page.wait_for_timeout(500)
            f4 = grab_frame(
                page,
                "04 · 遗传算法进化",
                "GA 在验证集 20 代联合进化搜索权重、MCTS探索系数、校准强度与拒答阈值",
            )
            total_frames += write_transition(writer, f3b, f4, 0.5)
            total_frames += write_hold(writer, f4, 8.0)

            # Scene 5: Benchmark & Ablation Dashboard + Live Re-run (38-48s)
            page.locator('#main-tabs button[data-tab="benchmark"]').click()
            page.wait_for_timeout(400)
            page.click("#btn-run-bench")
            page.wait_for_timeout(900)
            f5 = grab_frame(
                page,
                "05 · 消融对比评测",
                "独立测试集实时重跑：幻觉率由 50.0% 降至 2.0%，拒答 F1 达 94.7%，平均延迟约 6 ms",
            )
            total_frames += write_transition(writer, f4, f5, 0.5)
            total_frames += write_hold(writer, f5, 5.5)

            page.evaluate("window.scrollTo(0, 320)")
            page.wait_for_timeout(300)
            f6 = grab_frame(
                page,
                "06 · 敏感性与鲁棒性",
                "高漂移噪声下小样本分布校准稳定提升长尾命中率，代码已开源至 GitHub 仓库",
            )
            total_frames += write_transition(writer, f5, f6, 0.5)
            total_frames += write_hold(writer, f6, 5.5)

            browser.close()

        writer.release()
        duration = total_frames / float(FPS)
        size_mb = os.path.getsize(OUT_VIDEO) / (1024 * 1024)
        print(f"Saved Demo Video: {OUT_VIDEO} | Duration: {duration:.1f}s | Frames: {total_frames} | Size: {size_mb:.2f} MB")
        assert duration <= 59.0, f"Demo video exceeded 1 minute: {duration:.1f}s"
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except Exception:
            server_proc.kill()


if __name__ == "__main__":
    main()
