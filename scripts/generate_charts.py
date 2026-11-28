#!/usr/bin/env python3
"""Generate reproducible benchmark charts directly from results/benchmark_summary.json.

Outputs:
1. assets/benchmark_overview.svg      (stdlib-only widescreen SVG for GitHub README)
2. assets/linkedin_benchmark_card.png (optional 2x Retina PNG rendered via headless Chrome)

Uses only the Python standard library.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    shutil.which("google-chrome") or "",
    shutil.which("chromium") or "",
]


def load_data(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_readme_svg(data: dict) -> str:
    lc = data["long_context_compression"]["backends"]
    sh = data["paired_short_handoffs"]
    ab = data["mtp_ablation_short_prompts"]

    mlx = lc["mlx_4bit_mtp"]
    gm = lc["gguf_q4_k_m_mtp"]
    gd = lc["gguf_q4_k_m_dflash2"]

    def bar_rows(
        x: int,
        y: int,
        width: int,
        title: str,
        subtitle: str,
        rows: list[tuple[str, float, float, str, str, str]],
    ) -> str:
        parts = [
            f'<rect x="{x}" y="{y}" width="{width}" height="218" rx="14" fill="#111A2E" stroke="#1E293B" stroke-width="1.5"/>',
            f'<text x="{x + 22}" y="{y + 34}" fill="#F8FAFC" font-size="16" font-weight="700">{html.escape(title)}</text>',
            f'<text x="{x + 22}" y="{y + 54}" fill="#94A3B8" font-size="12">{html.escape(subtitle)}</text>',
        ]
        bar_x = x + 22
        bar_max_w = width - 44
        row_y = y + 86
        for label, val, row_max, val_str, note, color in rows:
            bw = max(14, round((val / row_max) * bar_max_w, 1))
            parts.append(
                f'<text x="{bar_x}" y="{row_y}" fill="#E2E8F0" font-size="13" font-weight="600">{html.escape(label)}</text>'
            )
            parts.append(
                f'<text x="{x + width - 22}" y="{row_y}" text-anchor="end" fill="{color}" font-size="13" font-weight="700">{html.escape(val_str)} <tspan fill="#94A3B8" font-weight="500" font-size="11">{html.escape(note)}</tspan></text>'
            )
            parts.append(
                f'<rect x="{bar_x}" y="{row_y + 8}" width="{bar_max_w}" height="12" rx="6" fill="#1E293B"/>'
            )
            parts.append(
                f'<rect x="{bar_x}" y="{row_y + 8}" width="{bw}" height="12" rx="6" fill="{color}"/>'
            )
            row_y += 42
        return "\n  ".join(parts)

    wall_panel = bar_rows(
        36,
        186,
        350,
        "Long Compression Wall Time",
        "12,545 in -> 7.9K-9.5K out (lower is better)",
        [
            ("MLX 4-bit + MTP", mlx["wall_seconds"], 760.0, f'{mlx["wall_seconds"]:.1f}s', "(-26% vs MTP)", "#10B981"),
            ("GGUF + MTP", gm["wall_seconds"], 760.0, f'{gm["wall_seconds"]:.1f}s', "(llama.cpp)", "#60A5FA"),
            ("GGUF + DFlash2", gd["wall_seconds"], 760.0, f'{gd["wall_seconds"]:.1f}s', "(2.23x slower)", "#F97316"),
        ],
    )

    prefill_panel = bar_rows(
        406,
        186,
        350,
        "Long-Context Prefill Speed",
        "12,545 prompt tokens, cold cache (higher is better)",
        [
            ("MLX 4-bit + MTP", mlx["prefill_tok_s"], 480.0, f'{mlx["prefill_tok_s"]:.1f} tok/s', "(1.91x)", "#22D3EE"),
            ("GGUF + DFlash2", gd["prefill_tok_s"], 480.0, f'{gd["prefill_tok_s"]:.1f} tok/s', "(54.7s)", "#F97316"),
            ("GGUF + MTP", gm["prefill_tok_s"], 480.0, f'{gm["prefill_tok_s"]:.1f} tok/s', "(55.8s)", "#60A5FA"),
        ],
    )

    decode_panel = bar_rows(
        776,
        186,
        348,
        "Long-Context Decode Speed",
        "Sustained synthesis throughput (higher is better)",
        [
            ("MLX 4-bit + MTP", mlx["decode_tok_s"], 32.0, f'{mlx["decode_tok_s"]:.2f} tok/s', "(86.6% acc)", "#10B981"),
            ("GGUF + MTP", gm["decode_tok_s"], 32.0, f'{gm["decode_tok_s"]:.2f} tok/s', "(depth 3)", "#60A5FA"),
            ("GGUF + DFlash2", gd["decode_tok_s"], 32.0, f'{gd["decode_tok_s"]:.2f} tok/s', "(collapsed)", "#F97316"),
        ],
    )

    short_panel = bar_rows(
        36,
        424,
        534,
        "Short Handoffs: Median Wall Time (n=5 paired prompts)",
        "984-1,688 in -> ~120 out · MLX prefill wins despite faster DFlash2 short decode",
        [
            ("MLX 4-bit + MTP", sh["mlx_4bit_mtp"]["median_wall_seconds"], 14.0, f'{sh["mlx_4bit_mtp"]["median_wall_seconds"]:.2f}s', f'({sh["mlx_4bit_mtp"]["median_decode_tok_s"]:.1f} tok/s dec · -22.1%)', "#10B981"),
            ("llama.cpp GGUF + DFlash2", sh["gguf_q4_k_m_dflash2"]["median_wall_seconds"], 14.0, f'{sh["gguf_q4_k_m_dflash2"]["median_wall_seconds"]:.2f}s', f'({sh["gguf_q4_k_m_dflash2"]["median_decode_tok_s"]:.1f} tok/s dec · -13.1%)', "#F97316"),
            ("llama.cpp GGUF + MTP", sh["gguf_q4_k_m_mtp"]["median_wall_seconds"], 14.0, f'{sh["gguf_q4_k_m_mtp"]["median_wall_seconds"]:.2f}s', f'({sh["gguf_q4_k_m_mtp"]["median_decode_tok_s"]:.1f} tok/s dec)', "#60A5FA"),
        ],
    )

    ablation_panel = bar_rows(
        590,
        424,
        534,
        "Native MTP Lift & 48 GiB Unified Memory Discipline",
        "Short greedy baseline (llama.cpp Q4_K_M) + MLX production RAM envelope",
        [
            ("GGUF + Native MTP (depth 3)", ab["gguf_mtp_decode_tok_s"], 28.0, f'{ab["gguf_mtp_decode_tok_s"]:.2f} tok/s', f'(+{ab["speedup_pct"]:.1f}%, 61% acc)', "#60A5FA"),
            ("Plain GGUF (no spec decode)", ab["plain_gguf_decode_tok_s"], 28.0, f'{ab["plain_gguf_decode_tok_s"]:.2f} tok/s', "(no speculative head)", "#64748B"),
            ("MLX + MTP Peak RAM / 48 GiB", mlx["peak_memory_gb"], 48.0, f'{mlx["peak_memory_gb"]:.1f} GB', "(+8 GB RAM-only APC cap)", "#22D3EE"),
        ],
    )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="696" viewBox="0 0 1160 696" role="img" aria-label="Apple Silicon MLX vs llama.cpp Benchmark Overview">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#090E1A"/>
      <stop offset="100%" stop-color="#0F172A"/>
    </linearGradient>
    <style>
      text {{ font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
    </style>
  </defs>
  <rect width="1160" height="696" rx="18" fill="url(#bg)"/>

  <!-- Header -->
  <rect x="36" y="28" width="388" height="26" rx="13" fill="#0F2937" stroke="#1E3A5F"/>
  <text x="50" y="45" fill="#38BDF8" font-size="11.5" font-weight="700" letter-spacing="0.7">APPLE M5 PRO (16-CORE GPU · 48 GiB · 307 GB/s)</text>
  <text x="36" y="88" fill="#F8FAFC" font-size="27" font-weight="800">Local 27B Agent Inference: MLX + MTP vs. llama.cpp</text>
  <text x="36" y="112" fill="#94A3B8" font-size="14">SHA-256 matched 173-turn context compression (12,545 prompt tokens) + 5 paired deterministic handoffs · Qwen3.8-27B 4-bit VLM</text>

  <!-- KPI Ribbon -->
  <rect x="36" y="128" width="350" height="42" rx="10" fill="#0D2229" stroke="#155E75"/>
  <text x="52" y="154" fill="#22D3EE" font-size="17" font-weight="800">1.91x</text>
  <text x="108" y="154" fill="#E2E8F0" font-size="13" font-weight="600">Faster Prefill (429.9 vs. 224.6 tok/s)</text>

  <rect x="406" y="128" width="350" height="42" rx="10" fill="#0B2620" stroke="#065F46"/>
  <text x="422" y="154" fill="#10B981" font-size="17" font-weight="800">86.6%</text>
  <text x="484" y="154" fill="#E2E8F0" font-size="13" font-weight="600">MTP Draft Acceptance (5,709 / 6,594)</text>

  <rect x="776" y="128" width="348" height="42" rx="10" fill="#172038" stroke="#1E40AF"/>
  <text x="792" y="154" fill="#38BDF8" font-size="17" font-weight="800">-26.1%</text>
  <text x="858" y="154" fill="#E2E8F0" font-size="12.5" font-weight="600">Wall Time vs. MTP (-55% vs. DFlash2)</text>

  <!-- Panels -->
  {wall_panel}
  {prefill_panel}
  {decode_panel}
  {short_panel}
  {ablation_panel}

  <!-- Footer -->
  <text x="36" y="672" fill="#64748B" font-size="11.5">Stack: mlx-vlm 0.8.1 · mlx 0.32.5 · llama.cpp b11671 · Warm weights, empty prompt cache, factual recall + tool-call + WebP vision verified</text>
  <text x="1124" y="672" text-anchor="end" fill="#64748B" font-size="11.5">Length-normalized MLX vs GGUF+MTP: -13.9%</text>
</svg>
"""


def build_linkedin_html(data: dict) -> str:
    lc = data["long_context_compression"]["backends"]
    cmp_ = data["long_context_compression"]["comparisons"]
    sh = data["paired_short_handoffs"]
    ab = data["mtp_ablation_short_prompts"]

    mlx = lc["mlx_4bit_mtp"]
    gm = lc["gguf_q4_k_m_mtp"]
    gd = lc["gguf_q4_k_m_dflash2"]

    def pct(val: float, maximum: float) -> str:
        return f"{min(100.0, max(8.0, (val / maximum) * 100.0)):.1f}%"

    def fmt_min_sec(sec: float) -> str:
        total = round(sec)
        return f"{total // 60}m {total % 60:02d}s"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1080px;
    height: 1350px;
    overflow: hidden;
    background: radial-gradient(circle at 12% 8%, #112240 0%, #0A101E 48%, #070B14 100%);
    color: #F8FAFC;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .canvas {{
    width: 1080px;
    height: 1350px;
    padding: 52px 56px 44px 56px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .kicker {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    background: rgba(34, 211, 238, 0.12);
    border: 1px solid rgba(34, 211, 238, 0.35);
    color: #38BDF8;
    font-size: 14px;
    font-weight: 800;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    padding: 9px 18px;
    border-radius: 999px;
    width: fit-content;
  }}
  .kicker-dot {{
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #10B981;
  }}
  h1 {{
    margin-top: 20px;
    font-size: 50px;
    line-height: 1.1;
    font-weight: 800;
    letter-spacing: -0.028em;
    color: #FFFFFF;
  }}
  h1 .hl {{
    background: linear-gradient(90deg, #34D399, #22D3EE);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }}
  .subtitle {{
    margin-top: 14px;
    font-size: 20px;
    line-height: 1.4;
    color: #94A3B8;
    font-weight: 500;
  }}
  .hero-card {{
    background: rgba(15, 23, 42, 0.88);
    border: 1.5px solid #1E293B;
    border-radius: 24px;
    padding: 32px 34px 28px 34px;
  }}
  .hero-top {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 28px;
  }}
  .hero-title {{
    font-size: 24px;
    font-weight: 800;
    color: #F8FAFC;
  }}
  .hero-hint {{
    font-size: 15px;
    font-weight: 600;
    color: #38BDF8;
  }}
  .bars {{
    display: flex;
    flex-direction: column;
    gap: 28px;
  }}
  .bar-row {{
    display: flex;
    flex-direction: column;
    gap: 9px;
  }}
  .row-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }}
  .row-left {{
    display: flex;
    align-items: center;
    gap: 12px;
  }}
  .row-name {{
    font-size: 22px;
    font-weight: 800;
    color: #F8FAFC;
  }}
  .badge {{
    font-size: 12.5px;
    font-weight: 800;
    letter-spacing: 0.04em;
    padding: 5px 12px;
    border-radius: 999px;
    text-transform: uppercase;
  }}
  .badge-win {{
    background: rgba(16, 185, 129, 0.16);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.45);
  }}
  .badge-slow {{
    background: rgba(249, 115, 22, 0.16);
    color: #FB923C;
    border: 1px solid rgba(249, 115, 22, 0.45);
  }}
  .row-time {{
    font-size: 28px;
    font-weight: 800;
    letter-spacing: -0.02em;
    white-space: nowrap;
  }}
  .row-time span {{
    font-size: 16px;
    font-weight: 600;
    color: #94A3B8;
    margin-left: 4px;
  }}
  .track {{
    width: 100%;
    height: 26px;
    border-radius: 999px;
    background: #1E293B;
    overflow: hidden;
  }}
  .fill {{
    height: 100%;
    border-radius: 999px;
  }}
  .row-desc {{
    font-size: 15.5px;
    color: #94A3B8;
    line-height: 1.35;
  }}
  .row-desc strong {{
    color: #E2E8F0;
    font-weight: 700;
  }}
  .insight-strip {{
    margin-top: 28px;
    background: rgba(56, 189, 248, 0.08);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-left: 4px solid #22D3EE;
    border-radius: 14px;
    padding: 16px 20px;
    font-size: 16.5px;
    line-height: 1.45;
    color: #E2E8F0;
  }}
  .insight-strip strong {{
    color: #38BDF8;
  }}
  .tiles {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 20px;
  }}
  .tile {{
    background: rgba(15, 23, 42, 0.88);
    border: 1.5px solid #1E293B;
    border-radius: 20px;
    padding: 24px 22px;
    position: relative;
    overflow: hidden;
  }}
  .tile::before {{
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 4px;
    background: var(--accent);
  }}
  .tile-num {{
    font-size: 40px;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: var(--accent);
    line-height: 1.05;
  }}
  .tile-title {{
    margin-top: 10px;
    font-size: 18px;
    font-weight: 800;
    color: #F8FAFC;
  }}
  .tile-text {{
    margin-top: 8px;
    font-size: 14.5px;
    line-height: 1.42;
    color: #94A3B8;
  }}
  .footer {{
    padding-top: 18px;
    border-top: 1px solid #1E293B;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .author {{
    font-size: 16px;
    font-weight: 700;
    color: #F1F5F9;
  }}
  .author span {{
    color: #64748B;
    font-weight: 500;
    margin-left: 8px;
  }}
  .repo {{
    font-size: 14.5px;
    font-weight: 700;
    color: #38BDF8;
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.25);
    padding: 7px 14px;
    border-radius: 999px;
  }}
</style>
</head>
<body>
<div class="canvas">
  <!-- Header -->
  <div>
    <div class="kicker"><span class="kicker-dot"></span>AI Systems Engineering &middot; Apple M5 Pro (48 GB)</div>
    <h1>How I Cut Local AI Agent<br/>Latency by <span class="hl">Up to 55%</span></h1>
    <p class="subtitle">Head-to-head benchmark of 3 local setups running the exact same 173-turn AI agent workload (27B multimodal model, 12.5K input tokens).</p>
  </div>

  <!-- Hero Single Chart -->
  <div class="hero-card">
    <div class="hero-top">
      <div class="hero-title">Total Time to Complete the Agent Task</div>
      <div class="hero-hint">Shorter bar = faster &amp; better</div>
    </div>

    <div class="bars">
      <!-- Winner -->
      <div class="bar-row">
        <div class="row-head">
          <div class="row-left">
            <span class="row-name">MLX 4-bit + Native MTP</span>
            <span class="badge badge-win">Fastest &middot; &minus;{cmp_["mlx_vs_gguf_mtp_wall_saved_pct"]:.0f}% to &minus;{cmp_["mlx_vs_gguf_dflash2_wall_saved_pct"]:.0f}%</span>
          </div>
          <div class="row-time" style="color:#34D399;">{fmt_min_sec(mlx["wall_seconds"])} <span>({mlx["wall_seconds"]:.0f}s)</span></div>
        </div>
        <div class="track">
          <div class="fill" style="width:{pct(mlx["wall_seconds"], 740)}; background:linear-gradient(90deg,#10B981,#22D3EE);"></div>
        </div>
        <div class="row-desc"><strong>Read (prefill):</strong> {mlx["prefill_tok_s"]:.0f} tok/s ({cmp_["mlx_vs_gguf_mtp_prefill_speedup_x"]:.1f}&times;) &middot; <strong>Write (decode):</strong> {mlx["decode_tok_s"]:.1f} tok/s &middot; <strong>RAM:</strong> {mlx["peak_memory_gb"]:.1f} GB</div>
      </div>

      <!-- Baseline -->
      <div class="bar-row">
        <div class="row-head">
          <div class="row-left">
            <span class="row-name">llama.cpp (GGUF + Native MTP)</span>
          </div>
          <div class="row-time" style="color:#60A5FA;">{fmt_min_sec(gm["wall_seconds"])} <span>({gm["wall_seconds"]:.0f}s)</span></div>
        </div>
        <div class="track">
          <div class="fill" style="width:{pct(gm["wall_seconds"], 740)}; background:#60A5FA;"></div>
        </div>
        <div class="row-desc"><strong>Read (prefill):</strong> {gm["prefill_tok_s"]:.0f} tok/s &middot; <strong>Write (decode):</strong> {gm["decode_tok_s"]:.1f} tok/s &middot; Solid baseline, nearly 2&times; slower reading context</div>
      </div>

      <!-- Trap -->
      <div class="bar-row">
        <div class="row-head">
          <div class="row-left">
            <span class="row-name">llama.cpp (GGUF + DFlash2)</span>
            <span class="badge badge-slow">2.2&times; Slower</span>
          </div>
          <div class="row-time" style="color:#FB923C;">{fmt_min_sec(gd["wall_seconds"])} <span>({gd["wall_seconds"]:.0f}s)</span></div>
        </div>
        <div class="track">
          <div class="fill" style="width:{pct(gd["wall_seconds"], 740)}; background:linear-gradient(90deg,#EA580C,#F97316);"></div>
        </div>
        <div class="row-desc"><strong>Read (prefill):</strong> {gd["prefill_tok_s"]:.0f} tok/s &middot; <strong>Write (decode):</strong> {gd["decode_tok_s"]:.1f} tok/s (collapsed from {sh["gguf_q4_k_m_dflash2"]["median_decode_tok_s"]:.1f} on short chats)</div>
      </div>
    </div>

    <div class="insight-strip">
      <strong>Key Engineering Finding:</strong> Short toy benchmarks would have picked the slowest backend. On real long-context agent work, <strong>MLX + MTP</strong> won both read and write speed &mdash; and even normalized for equal output length, it still finishes <strong>{cmp_["mlx_vs_gguf_mtp_length_normalized_saved_pct"]:.0f}% faster</strong>.
    </div>
  </div>

  <!-- 3 Simple Impact Tiles -->
  <div class="tiles">
    <div class="tile" style="--accent:#22D3EE;">
      <div class="tile-num">{cmp_["mlx_vs_gguf_mtp_prefill_speedup_x"]:.1f}&times;</div>
      <div class="tile-title">Faster Read (Prefill)</div>
      <div class="tile-text">{mlx["prefill_tok_s"]:.0f} vs. {gm["prefill_tok_s"]:.0f} tok/s &mdash; cut first-token wait from 56s to 29s (and {sh["mlx_4bit_mtp"]["median_wall_seconds"]:.1f}s on short handoffs).</div>
    </div>
    <div class="tile" style="--accent:#10B981;">
      <div class="tile-num">{mlx["decode_tok_s"]:.1f} <span style="font-size:21px; font-weight:700;">tok/s</span></div>
      <div class="tile-title">Sustained Write (Decode)</div>
      <div class="tile-text">{mlx["draft_acceptance_pct"]:.1f}% MTP draft acceptance &mdash; up from {ab["plain_gguf_decode_tok_s"]:.1f} tok/s plain GGUF, inside {mlx["peak_memory_gb"]:.1f} GB RAM.</div>
    </div>
    <div class="tile" style="--accent:#60A5FA;">
      <div class="tile-num">100%</div>
      <div class="tile-title">Verified &amp; Always-On</div>
      <div class="tile-text">Automated checks for auth, tool calling, image vision, factual recall &amp; crash recovery.</div>
    </div>
  </div>

  <!-- Clean Footer -->
  <div class="footer">
    <div class="author">Ganeshkumar Marimuthu <span>&middot; AI &amp; ML Engineer</span></div>
    <div class="repo">github.com/mganesh1610/apple-silicon-mlx-mtp-benchmark</div>
  </div>
</div>
</body>
</html>
"""


def find_chrome() -> str | None:
    for candidate in CHROME_CANDIDATES:
        if candidate and Path(candidate).exists():
            return candidate
    return None


def render_png(html_text: str, png_path: Path) -> None:
    chrome = find_chrome()
    if not chrome:
        raise RuntimeError("No Chrome/Edge binary found to render PNG.")
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(html_text)
        tmp_path = Path(tmp.name)
    try:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            "--window-size=1080,1350",
            f"--screenshot={png_path}",
            tmp_path.as_uri(),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=repo_root / "results" / "benchmark_summary.json")
    parser.add_argument("--svg-out", type=Path, default=repo_root / "assets" / "benchmark_overview.svg")
    parser.add_argument("--png-out", type=Path, default=repo_root / "assets" / "linkedin_benchmark_card.png")
    parser.add_argument("--skip-png", action="store_true", help="Only generate the stdlib SVG")
    args = parser.parse_args()

    data = load_data(args.input)
    args.svg_out.parent.mkdir(parents=True, exist_ok=True)
    args.svg_out.write_text(build_readme_svg(data), encoding="utf-8")
    print(f"Wrote {args.svg_out}")

    if not args.skip_png:
        render_png(build_linkedin_html(data), args.png_out)
        print(f"Wrote {args.png_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
