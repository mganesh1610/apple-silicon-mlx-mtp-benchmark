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
    hw = data["hardware"]

    mlx = lc["mlx_4bit_mtp"]
    gm = lc["gguf_q4_k_m_mtp"]
    gd = lc["gguf_q4_k_m_dflash2"]

    def pct(val: float, maximum: float) -> str:
        return f"{min(100.0, max(4.0, (val / maximum) * 100.0)):.1f}%"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1200px;
    height: 1296px;
    overflow: hidden;
    background: linear-gradient(155deg, #070B14 0%, #0E172A 55%, #091322 100%);
    color: #F8FAFC;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .canvas {{
    width: 1200px;
    height: 1296px;
    padding: 40px 48px 30px 48px;
    display: flex;
    flex-direction: column;
    gap: 20px;
  }}
  .badge {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: #38BDF8;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 7px 14px;
    border-radius: 999px;
    width: fit-content;
  }}
  .dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10B981;
  }}
  h1 {{
    margin-top: 12px;
    font-size: 38px;
    line-height: 1.15;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #FFFFFF;
  }}
  .subtitle {{
    margin-top: 8px;
    font-size: 17px;
    color: #94A3B8;
    line-height: 1.4;
  }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 18px;
  }}
  .kpi {{
    background: rgba(17, 26, 46, 0.92);
    border: 1px solid #1E293B;
    border-radius: 16px;
    padding: 18px 20px;
    position: relative;
    overflow: hidden;
  }}
  .kpi::before {{
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: var(--accent);
  }}
  .kpi-num {{
    font-size: 36px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--accent);
    line-height: 1.1;
  }}
  .kpi-label {{
    margin-top: 6px;
    font-size: 15px;
    font-weight: 700;
    color: #F1F5F9;
  }}
  .kpi-sub {{
    margin-top: 4px;
    font-size: 13px;
    color: #94A3B8;
  }}
  .card {{
    background: rgba(17, 26, 46, 0.88);
    border: 1px solid #1E293B;
    border-radius: 18px;
    padding: 22px 24px;
  }}
  .card-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 18px;
  }}
  .card-title {{
    font-size: 20px;
    font-weight: 800;
    color: #F8FAFC;
  }}
  .card-meta {{
    font-size: 13px;
    color: #94A3B8;
    font-weight: 500;
  }}
  .three-col {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 22px;
  }}
  .mini-panel {{
    background: rgba(11, 18, 32, 0.72);
    border: 1px solid #1E293B;
    border-radius: 14px;
    padding: 16px 18px;
  }}
  .mini-title {{
    font-size: 15px;
    font-weight: 700;
    color: #E2E8F0;
    margin-bottom: 3px;
  }}
  .mini-hint {{
    font-size: 12px;
    color: #64748B;
    margin-bottom: 14px;
  }}
  .bar-group {{
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}
  .bar-meta {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 6px;
  }}
  .bar-name {{
    font-size: 13px;
    font-weight: 600;
    color: #CBD5E1;
  }}
  .bar-val {{
    font-size: 14px;
    font-weight: 800;
  }}
  .bar-track {{
    width: 100%;
    height: 12px;
    border-radius: 999px;
    background: #1E293B;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 999px;
  }}
  .bar-tag {{
    margin-top: 4px;
    font-size: 11.5px;
    color: #94A3B8;
  }}
  .footnote {{
    margin-top: 14px;
    padding-top: 12px;
    border-top: 1px solid #1E293B;
    font-size: 13px;
    color: #94A3B8;
    display: flex;
    justify-content: space-between;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1.08fr 0.92fr;
    gap: 20px;
  }}
  .pill {{
    display: inline-block;
    font-size: 11px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    margin-left: 6px;
    vertical-align: middle;
  }}
  .pill-win {{ background: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.35); }}
  .pill-warn {{ background: rgba(249, 115, 22, 0.16); color: #FB923C; border: 1px solid rgba(249, 115, 22, 0.35); }}
  .mem-bar {{
    display: flex;
    width: 100%;
    height: 22px;
    border-radius: 8px;
    overflow: hidden;
    background: #1E293B;
    margin-top: 10px;
    margin-bottom: 10px;
  }}
  .mem-legend {{
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    color: #CBD5E1;
  }}
  .swatch {{
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 2px;
    margin-right: 5px;
  }}
  .takeaways {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
  }}
  .takeaway {{
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid #1E293B;
    border-radius: 14px;
    padding: 15px 17px;
  }}
  .takeaway-kicker {{
    font-size: 12px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #38BDF8;
    margin-bottom: 5px;
  }}
  .takeaway-text {{
    font-size: 13.5px;
    line-height: 1.42;
    color: #CBD5E1;
  }}
  .footer {{
    margin-top: auto;
    padding-top: 12px;
    border-top: 1px solid #1E293B;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    font-size: 12px;
    color: #64748B;
  }}
  .footer strong {{
    color: #94A3B8;
    font-weight: 600;
  }}
  .footer-repo {{
    white-space: nowrap;
    color: #94A3B8;
    font-weight: 700;
  }}
</style>
</head>
<body>
<div class="canvas">
  <!-- Header -->
  <div>
    <div class="badge"><span class="dot"></span>Apple Silicon Systems Benchmark &middot; {hw["machine"]} &middot; {hw["gpu_cores"]}-Core GPU &middot; {hw["unified_memory_gib"]} GiB ({hw["memory_bandwidth_gb_s"]} GB/s)</div>
    <h1>MLX + MTP vs. llama.cpp on Real Agent Workloads</h1>
    <p class="subtitle">Controlled comparison on a 27B 4-bit Qwen3.8 VLM using the exact same SHA-256 verified 173-turn context-compression prompt (12,545 input tokens) + 5 paired greedy handoffs.</p>
  </div>

  <!-- KPI Row -->
  <div class="kpis">
    <div class="kpi" style="--accent: #22D3EE;">
      <div class="kpi-num">{cmp_["mlx_vs_gguf_mtp_prefill_speedup_x"]:.2f}&times;</div>
      <div class="kpi-label">Faster Prefill (TTFT)</div>
      <div class="kpi-sub">{mlx["prefill_tok_s"]:.1f} vs. {gm["prefill_tok_s"]:.1f} tok/s ({mlx["prompt_eval_seconds"]:.1f}s vs. {gm["prompt_eval_seconds"]:.1f}s)</div>
    </div>
    <div class="kpi" style="--accent: #10B981;">
      <div class="kpi-num">{mlx["draft_acceptance_pct"]:.1f}%</div>
      <div class="kpi-label">MTP Speculative Acceptance</div>
      <div class="kpi-sub">{mlx["draft_tokens_accepted"]:,} / {mlx["draft_tokens"]:,} drafted tokens accepted</div>
    </div>
    <div class="kpi" style="--accent: #38BDF8;">
      <div class="kpi-num">&minus;{cmp_["mlx_vs_gguf_mtp_wall_saved_pct"]:.1f}% / &minus;{cmp_["mlx_vs_gguf_dflash2_wall_saved_pct"]:.1f}%</div>
      <div class="kpi-label">End-to-End Wall Time Saved</div>
      <div class="kpi-sub">{mlx["wall_seconds"]:.1f}s vs. {gm["wall_seconds"]:.1f}s (GGUF+MTP) &amp; {gd["wall_seconds"]:.1f}s (DFlash2)</div>
    </div>
  </div>

  <!-- Panel 1: Long Agent Compression -->
  <div class="card">
    <div class="card-head">
      <div class="card-title">1. Long Agent Context Compression</div>
      <div class="card-meta">12,545 in &rarr; 7.9K&ndash;9.5K out &middot; Empty cache &middot; Factual recall &amp; 57 ledger IDs verified</div>
    </div>
    <div class="three-col">
      <!-- Wall Time -->
      <div class="mini-panel">
        <div class="mini-title">Total Wall Time</div>
        <div class="mini-hint">Lower is better</div>
        <div class="bar-group">
          <div>
            <div class="bar-meta"><span class="bar-name">MLX 4-bit + MTP</span><span class="bar-val" style="color:#10B981;">{mlx["wall_seconds"]:.1f}s</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:{pct(mlx["wall_seconds"], 750)}; background:linear-gradient(90deg,#10B981,#22D3EE);"></div></div>
            <div class="bar-tag">5m 21s <span class="pill pill-win">FASTEST</span></div>
          </div>
          <div>
            <div class="bar-meta"><span class="bar-name">GGUF + MTP</span><span class="bar-val" style="color:#60A5FA;">{gm["wall_seconds"]:.1f}s</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:{pct(gm["wall_seconds"], 750)}; background:#60A5FA;"></div></div>
            <div class="bar-tag">7m 15s (llama.cpp b11671)</div>
          </div>
          <div>
            <div class="bar-meta"><span class="bar-name">GGUF + DFlash2</span><span class="bar-val" style="color:#FB923C;">{gd["wall_seconds"]:.1f}s</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:{pct(gd["wall_seconds"], 750)}; background:#F97316;"></div></div>
            <div class="bar-tag">11m 56s <span class="pill pill-warn">2.23&times; SLOWER</span></div>
          </div>
        </div>
      </div>

      <!-- Prefill -->
      <div class="mini-panel">
        <div class="mini-title">Prefill Throughput</div>
        <div class="mini-hint">Higher is better (12,545 tokens)</div>
        <div class="bar-group">
          <div>
            <div class="bar-meta"><span class="bar-name">MLX 4-bit + MTP</span><span class="bar-val" style="color:#22D3EE;">{mlx["prefill_tok_s"]:.1f} tok/s</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:{pct(mlx["prefill_tok_s"], 460)}; background:linear-gradient(90deg,#06B6D4,#22D3EE);"></div></div>
            <div class="bar-tag">29.2s TTFT <span class="pill pill-win">1.91&times;</span></div>
          </div>
          <div>
            <div class="bar-meta"><span class="bar-name">GGUF + DFlash2</span><span class="bar-val" style="color:#FB923C;">{gd["prefill_tok_s"]:.1f} tok/s</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:{pct(gd["prefill_tok_s"], 460)}; background:#F97316;"></div></div>
            <div class="bar-tag">54.7s prompt eval</div>
          </div>
          <div>
            <div class="bar-meta"><span class="bar-name">GGUF + MTP</span><span class="bar-val" style="color:#60A5FA;">{gm["prefill_tok_s"]:.1f} tok/s</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:{pct(gm["prefill_tok_s"], 460)}; background:#60A5FA;"></div></div>
            <div class="bar-tag">55.8s prompt eval</div>
          </div>
        </div>
      </div>

      <!-- Decode -->
      <div class="mini-panel">
        <div class="mini-title">Long-Context Decode</div>
        <div class="mini-hint">Higher is better (sustained output)</div>
        <div class="bar-group">
          <div>
            <div class="bar-meta"><span class="bar-name">MLX 4-bit + MTP</span><span class="bar-val" style="color:#10B981;">{mlx["decode_tok_s"]:.2f} tok/s</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:{pct(mlx["decode_tok_s"], 30)}; background:linear-gradient(90deg,#10B981,#34D399);"></div></div>
            <div class="bar-tag">86.6% draft acceptance</div>
          </div>
          <div>
            <div class="bar-meta"><span class="bar-name">GGUF + MTP</span><span class="bar-val" style="color:#60A5FA;">{gm["decode_tok_s"]:.2f} tok/s</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:{pct(gm["decode_tok_s"], 30)}; background:#60A5FA;"></div></div>
            <div class="bar-tag">Native draft-mtp (depth 3)</div>
          </div>
          <div>
            <div class="bar-meta"><span class="bar-name">GGUF + DFlash2</span><span class="bar-val" style="color:#FB923C;">{gd["decode_tok_s"]:.2f} tok/s</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:{pct(gd["decode_tok_s"], 30)}; background:#F97316;"></div></div>
            <div class="bar-tag">Regressed on long synthesis</div>
          </div>
        </div>
      </div>
    </div>
    <div class="footnote">
      <span><strong>Length-normalized check:</strong> Scaled to GGUF's 9,352-token output, MLX + MTP still saves <strong>{cmp_["mlx_vs_gguf_mtp_length_normalized_saved_pct"]:.1f}%</strong> ({cmp_["mlx_length_normalized_wall_s_at_9352_out"]:.1f}s vs. {gm["wall_seconds"]:.1f}s).</span>
      <span>Prompt SHA-256: <code>c4ee0661...0b8555</code></span>
    </div>
  </div>

  <!-- Panel 2: Workload Crossover + Memory Budget -->
  <div class="two-col">
    <div class="card">
      <div class="card-head" style="margin-bottom:14px;">
        <div class="card-title">2. Short Handoffs Crossover</div>
        <div class="card-meta">n=5 paired &middot; 1K&ndash;1.7K in &rarr; ~120 out</div>
      </div>
      <div class="bar-group">
        <div>
          <div class="bar-meta"><span class="bar-name">MLX 4-bit + MTP <span class="pill pill-win">&minus;22.1% vs GGUF+MTP</span></span><span class="bar-val" style="color:#10B981;">{sh["mlx_4bit_mtp"]["median_wall_seconds"]:.2f}s median</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:{pct(sh["mlx_4bit_mtp"]["median_wall_seconds"], 13.5)}; background:linear-gradient(90deg,#10B981,#22D3EE);"></div></div>
          <div class="bar-tag">Decode {sh["mlx_4bit_mtp"]["median_decode_tok_s"]:.1f} tok/s &middot; Won end-to-end latency via 1.91&times; faster prefill</div>
        </div>
        <div>
          <div class="bar-meta"><span class="bar-name">GGUF + DFlash2 <span class="pill pill-warn">Won short decode, lost long</span></span><span class="bar-val" style="color:#FB923C;">{sh["gguf_q4_k_m_dflash2"]["median_wall_seconds"]:.2f}s median</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:{pct(sh["gguf_q4_k_m_dflash2"]["median_wall_seconds"], 13.5)}; background:#F97316;"></div></div>
          <div class="bar-tag">Decode {sh["gguf_q4_k_m_dflash2"]["median_decode_tok_s"]:.1f} tok/s (fastest short decode, but slower total wall time than MLX)</div>
        </div>
        <div>
          <div class="bar-meta"><span class="bar-name">GGUF + MTP</span><span class="bar-val" style="color:#60A5FA;">{sh["gguf_q4_k_m_mtp"]["median_wall_seconds"]:.2f}s median</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:{pct(sh["gguf_q4_k_m_mtp"]["median_wall_seconds"], 13.5)}; background:#60A5FA;"></div></div>
          <div class="bar-tag">Decode {sh["gguf_q4_k_m_mtp"]["median_decode_tok_s"]:.1f} tok/s &middot; Range {sh["gguf_q4_k_m_mtp"]["range_wall_seconds"][0]:.2f}s&ndash;{sh["gguf_q4_k_m_mtp"]["range_wall_seconds"][1]:.2f}s</div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-head" style="margin-bottom:14px;">
        <div class="card-title">3. MTP Ablation &amp; 48 GiB Budget</div>
        <div class="card-meta">Zero swap thrashing</div>
      </div>
      <div class="bar-group" style="gap:11px;">
        <div>
          <div class="bar-meta"><span class="bar-name">Plain GGUF (no spec decode)</span><span class="bar-val" style="color:#94A3B8;">{ab["plain_gguf_decode_tok_s"]:.2f} tok/s</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:{pct(ab["plain_gguf_decode_tok_s"], 28)}; background:#64748B;"></div></div>
        </div>
        <div>
          <div class="bar-meta"><span class="bar-name">GGUF + Native MTP <span class="pill pill-win">+{ab["speedup_pct"]:.1f}%</span></span><span class="bar-val" style="color:#60A5FA;">{ab["gguf_mtp_decode_tok_s"]:.2f} tok/s</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:{pct(ab["gguf_mtp_decode_tok_s"], 28)}; background:#60A5FA;"></div></div>
        </div>
      </div>
      <div style="margin-top:18px; padding-top:14px; border-top:1px solid #1E293B;">
        <div style="font-size:13.5px; font-weight:700; color:#E2E8F0;">48 GiB Unified Memory Allocation (MLX Production)</div>
        <div class="mem-bar">
          <div style="width:{(mlx["peak_memory_gb"]/48)*100:.1f}%; background:linear-gradient(90deg,#10B981,#22D3EE);"></div>
          <div style="width:{(8.0/48)*100:.1f}%; background:#6366F1;"></div>
          <div style="width:{((48-mlx["peak_memory_gb"]-8.0)/48)*100:.1f}%; background:#1E293B;"></div>
        </div>
        <div class="mem-legend">
          <span><span class="swatch" style="background:#22D3EE;"></span>Model Peak: {mlx["peak_memory_gb"]:.1f} GB</span>
          <span><span class="swatch" style="background:#6366F1;"></span>RAM-Only APC: 8.0 GB</span>
          <span><span class="swatch" style="background:#475569;"></span>OS Headroom: {48 - mlx["peak_memory_gb"] - 8.0:.1f} GB</span>
        </div>
      </div>
    </div>
  </div>

  <!-- Engineering Takeaways -->
  <div class="takeaways">
    <div class="takeaway">
      <div class="takeaway-kicker">Takeaway 01 &middot; Beware Toy Benchmarks</div>
      <div class="takeaway-text">External DFlash2 won short 120-token decode (25.7 tok/s) in llama.cpp, then collapsed to <strong>14.4 tok/s</strong> (716s) on long 20K-token synthesis.</div>
    </div>
    <div class="takeaway">
      <div class="takeaway-kicker">Takeaway 02 &middot; Prefill Dominates Agents</div>
      <div class="takeaway-text">Agent turns spend most wall time reading context. MLX's <strong>1.91&times; prefill lead</strong> won both short handoffs (8.76s) and long compression (321s).</div>
    </div>
    <div class="takeaway">
      <div class="takeaway-kicker">Takeaway 03 &middot; Production Reliability</div>
      <div class="takeaway-text">Decoupled single-slot <code>launchd</code> daemon, bounded RAM-only APC, auth enforcement, plus automated tool-call, vision, and factual recall checks.</div>
    </div>
  </div>

  <!-- Footer -->
  <div class="footer">
    <div><strong>Stack:</strong> mlx-vlm 0.8.1 &middot; mlx 0.32.5 &middot; llama.cpp b11671 &middot; Native Metal/DFlash2 MLX engines can run faster on 20-core M5 Pro</div>
    <div class="footer-repo">github.com/mganesh1610/apple-silicon-mlx-mtp-benchmark</div>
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
            "--window-size=1200,1296",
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
