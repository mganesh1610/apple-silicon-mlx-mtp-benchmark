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
    df = data["mlx_dflash2_ablation_and_vision"]

    mlx = lc["mlx_4bit_mtp"]
    md = lc["mlx_4bit_dflash2"]
    gm = lc["gguf_q4_k_m_mtp"]
    gd = lc["gguf_q4_k_m_dflash2"]

    def bar_rows(
        x: int,
        y: int,
        width: int,
        title: str,
        subtitle: str,
        rows: list[tuple[str, float, float, str, str, str]],
        height: int = 256,
        footer_lines: list[str] | None = None,
    ) -> str:
        parts = [
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="14" fill="#111A2E" stroke="#1E293B" stroke-width="1.5"/>',
            f'<text x="{x + 22}" y="{y + 32}" fill="#F8FAFC" font-size="15.5" font-weight="700">{html.escape(title)}</text>',
            f'<text x="{x + 22}" y="{y + 52}" fill="#94A3B8" font-size="11.5">{html.escape(subtitle)}</text>',
        ]
        bar_x = x + 22
        bar_max_w = width - 44
        row_y = y + 83
        for label, val, row_max, val_str, note, color in rows:
            bw = max(14, round((val / row_max) * bar_max_w, 1))
            parts.append(
                f'<text x="{bar_x}" y="{row_y}" fill="#E2E8F0" font-size="12.5" font-weight="600">{html.escape(label)}</text>'
            )
            parts.append(
                f'<text x="{x + width - 22}" y="{row_y}" text-anchor="end" fill="{color}" font-size="12.5" font-weight="700">{html.escape(val_str)} <tspan fill="#94A3B8" font-weight="500" font-size="10.8">{html.escape(note)}</tspan></text>'
            )
            parts.append(
                f'<rect x="{bar_x}" y="{row_y + 8}" width="{bar_max_w}" height="11" rx="5.5" fill="#1E293B"/>'
            )
            parts.append(
                f'<rect x="{bar_x}" y="{row_y + 8}" width="{bw}" height="11" rx="5.5" fill="{color}"/>'
            )
            row_y += 41
        if footer_lines:
            sep_y = y + height - 54
            parts.append(
                f'<line x1="{bar_x}" y1="{sep_y}" x2="{x + width - 22}" y2="{sep_y}" stroke="#1E293B" stroke-width="1"/>'
            )
            fy = sep_y + 19
            for line in footer_lines:
                parts.append(
                    f'<text x="{bar_x}" y="{fy}" fill="#94A3B8" font-size="11">{html.escape(line)}</text>'
                )
                fy += 18
        return "\n  ".join(parts)

    wall_panel = bar_rows(
        36,
        186,
        350,
        "Long Compression Wall Time",
        "12.5K in -> 7.9K-9.5K out (*DFlash2 norm @7.9K)",
        [
            ("MLX + MTP", mlx["wall_seconds"], 760.0, f'{mlx["wall_seconds"]:.1f}s', "(-26% vs GGUF)", "#10B981"),
            ("MLX + DFlash2", md["length_normalized_wall_s_at_7908_out"], 760.0, f'{md["length_normalized_wall_s_at_7908_out"]:.1f}s*', "(+10.4% norm)", "#A855F7"),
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
            ("MLX + MTP", mlx["prefill_tok_s"], 480.0, f'{mlx["prefill_tok_s"]:.1f} tok/s', "(29.2s · 1.91x)", "#22D3EE"),
            ("MLX + DFlash2", md["prefill_tok_s"], 480.0, f'{md["prefill_tok_s"]:.1f} tok/s', "(34.7s · -16%)", "#A855F7"),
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
            ("MLX + MTP", mlx["decode_tok_s"], 32.0, f'{mlx["decode_tok_s"]:.2f} tok/s', "(3.60 tok/rd)", "#10B981"),
            ("MLX + DFlash2", md["decode_tok_s"], 32.0, f'{md["decode_tok_s"]:.2f} tok/s', "(5.65 tok/rd)", "#A855F7"),
            ("GGUF + MTP", gm["decode_tok_s"], 32.0, f'{gm["decode_tok_s"]:.2f} tok/s', "(depth 3)", "#60A5FA"),
            ("GGUF + DFlash2", gd["decode_tok_s"], 32.0, f'{gd["decode_tok_s"]:.2f} tok/s', "(collapsed)", "#F97316"),
        ],
    )

    c0 = df["short_coding_512"]["greedy_t0"]
    c6 = df["short_coding_512"]["sampled_t06"]
    vis = df["vision_webp"]

    short_panel = bar_rows(
        36,
        462,
        534,
        "Short Handoffs (n=5 paired) & MLX DFlash2 Checks",
        "984-1,688 in -> ~120 out · MLX prefill wins end-to-end despite faster DFlash2 short decode",
        [
            ("MLX 4-bit + MTP", sh["mlx_4bit_mtp"]["median_wall_seconds"], 14.0, f'{sh["mlx_4bit_mtp"]["median_wall_seconds"]:.2f}s', f'({sh["mlx_4bit_mtp"]["median_decode_tok_s"]:.1f} tok/s dec · -22.1%)', "#10B981"),
            ("llama.cpp GGUF + DFlash2", sh["gguf_q4_k_m_dflash2"]["median_wall_seconds"], 14.0, f'{sh["gguf_q4_k_m_dflash2"]["median_wall_seconds"]:.2f}s', f'({sh["gguf_q4_k_m_dflash2"]["median_decode_tok_s"]:.1f} tok/s dec · -13.1%)', "#F97316"),
            ("llama.cpp GGUF + MTP", sh["gguf_q4_k_m_mtp"]["median_wall_seconds"], 14.0, f'{sh["gguf_q4_k_m_mtp"]["median_wall_seconds"]:.2f}s', f'({sh["gguf_q4_k_m_mtp"]["median_decode_tok_s"]:.1f} tok/s dec · baseline)', "#60A5FA"),
        ],
        height=256,
        footer_lines=[
            f'MLX + DFlash2 512t code: {c0["decode_tok_s"]:.2f} tok/s (T=0, {c0["tokens_per_round"]:.2f} tok/rd) · {c6["decode_tok_s"]:.2f} tok/s (T=0.6, {c6["tokens_per_round"]:.2f} tok/rd)',
            f'MLX + DFlash2 WebP vision: {vis["decode_tok_s"]:.2f} tok/s ({vis["draft_acceptance_pct"]:.1f}% acc, {vis["wall_seconds"]:.2f}s) · {md["wall_seconds"]:.1f}s raw @ {md["generated_tokens"]:,} out',
        ],
    )

    ablation_panel = bar_rows(
        590,
        462,
        534,
        "Why MLX + DFlash2 Trailed & Baseline MTP Lift",
        "MLX per-round latency & memory overhead vs. llama.cpp native MTP speedup",
        [
            ("MLX + MTP Round Latency", mlx["ms_per_round"], 260.0, f'{mlx["ms_per_round"]:.1f} ms/rd', f'({mlx["tokens_per_round"]:.2f} tok/rd · {mlx["peak_memory_gb"]:.1f} GB RAM)', "#10B981"),
            ("MLX + DFlash2 Round Latency", md["ms_per_round"], 260.0, f'{md["ms_per_round"]:.1f} ms/rd', f'({md["tokens_per_round"]:.2f} tok/rd · 1.72x · {md["peak_memory_gb"]:.1f} GB)', "#A855F7"),
            ("GGUF + Native MTP (short)", ab["gguf_mtp_decode_tok_s"], 28.0, f'{ab["gguf_mtp_decode_tok_s"]:.2f} tok/s', f'(+{ab["speedup_pct"]:.1f}% vs plain · 61% acc)', "#60A5FA"),
            ("Plain GGUF (no spec decode)", ab["plain_gguf_decode_tok_s"], 28.0, f'{ab["plain_gguf_decode_tok_s"]:.2f} tok/s', "(baseline · no speculative head)", "#64748B"),
        ],
        height=256,
    )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="768" viewBox="0 0 1160 768" role="img" aria-label="Apple Silicon MLX vs llama.cpp Benchmark Overview">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#090E1A"/>
      <stop offset="100%" stop-color="#0F172A"/>
    </linearGradient>
    <style>
      text {{ font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
    </style>
  </defs>
  <rect width="1160" height="768" rx="18" fill="url(#bg)"/>

  <!-- Header -->
  <rect x="36" y="28" width="388" height="26" rx="13" fill="#0F2937" stroke="#1E3A5F"/>
  <text x="50" y="45" fill="#38BDF8" font-size="11.5" font-weight="700" letter-spacing="0.7">APPLE M5 PRO (16-CORE GPU · 48 GiB · 307 GB/s)</text>
  <text x="36" y="88" fill="#F8FAFC" font-size="27" font-weight="800">Local 27B Agent Inference: MLX (MTP &amp; DFlash2) vs. llama.cpp</text>
  <text x="36" y="112" fill="#94A3B8" font-size="13.5">SHA-256 matched 173-turn context compression (12,545 prompt tokens) + short handoffs &amp; DFlash2 ablation · Qwen3.8-27B 4-bit VLM</text>

  <!-- KPI Ribbon -->
  <rect x="36" y="128" width="350" height="42" rx="10" fill="#0D2229" stroke="#155E75"/>
  <text x="52" y="154" fill="#22D3EE" font-size="17" font-weight="800">1.91x</text>
  <text x="104" y="154" fill="#E2E8F0" font-size="12.3" font-weight="600">Prefill vs. GGUF (+19% vs. DFlash2)</text>

  <rect x="406" y="128" width="350" height="42" rx="10" fill="#0B2620" stroke="#065F46"/>
  <text x="422" y="154" fill="#10B981" font-size="17" font-weight="800">86.6%</text>
  <text x="482" y="154" fill="#E2E8F0" font-size="12" font-weight="600">Acc. (MTP 133 vs. DFlash2 229 ms/rd)</text>

  <rect x="776" y="128" width="348" height="42" rx="10" fill="#172038" stroke="#1E40AF"/>
  <text x="792" y="154" fill="#38BDF8" font-size="17" font-weight="800">-26.1%</text>
  <text x="858" y="154" fill="#E2E8F0" font-size="12.2" font-weight="600">vs. GGUF+MTP (-55% vs. DFlash2)</text>

  <!-- Panels -->
  {wall_panel}
  {prefill_panel}
  {decode_panel}
  {short_panel}
  {ablation_panel}

  <!-- Footer -->
  <text x="36" y="746" fill="#64748B" font-size="11.2">Stack: mlx-vlm 0.8.1 · mlx 0.32.5 · incoai/Qwen3.8-27B-DFlash2 (BF16) · llama.cpp b11671 · Cold cache, factual + vision verified</text>
  <text x="1124" y="746" text-anchor="end" fill="#64748B" font-size="11.2">*MLX+DFlash2 norm @7.9K out (413s @9.4K vs 374s MTP)</text>
</svg>
"""


def build_linkedin_html(data: dict) -> str:
    lc = data["long_context_compression"]["backends"]
    cmp_ = data["long_context_compression"]["comparisons"]
    sh = data["paired_short_handoffs"]
    ab = data["mtp_ablation_short_prompts"]
    df = data["mlx_dflash2_ablation_and_vision"]

    mlx = lc["mlx_4bit_mtp"]
    md = lc["mlx_4bit_dflash2"]
    gm = lc["gguf_q4_k_m_mtp"]
    gd = lc["gguf_q4_k_m_dflash2"]

    def fmt_min_sec(sec: float) -> str:
        total = round(sec)
        return f"{total // 60}m {total % 60:02d}s"

    # Plot coordinates for real stacked Read (prefill) + Write (decode) horizontal bar chart
    axis_max = 940.0
    plot_left = 8
    plot_right = 952
    plot_w = plot_right - plot_left

    def sx(val: float) -> float:
        return round(plot_left + (val / axis_max) * plot_w, 1)

    def sw(val: float) -> float:
        return round((val / axis_max) * plot_w, 1)

    grid_ticks = [0, 200, 400, 600, 800]
    grid_svg = []
    for tick in grid_ticks:
        gx = sx(tick)
        stroke = "#CBD5E1" if tick == 0 else "#E5E7EB"
        dash = "" if tick == 0 else ' stroke-dasharray="4 4"'
        anchor = "start" if tick == 0 else "middle"
        grid_svg.append(f'<line x1="{gx}" y1="18" x2="{gx}" y2="342" stroke="{stroke}" stroke-width="1.5"{dash}/>')
        grid_svg.append(
            f'<text x="{gx}" y="366" text-anchor="{anchor}" fill="#6B7280" font-size="14" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">{tick}s</text>'
        )

    md_norm = md["length_normalized_wall_s_at_7908_out"]
    md_norm_dec = md["length_normalized_decode_s_at_7908_out"]

    bar_specs = [
        (
            "MLX 4-bit + Native MTP",
            "My setup · 86.6% acc · 133 ms/rd · 20.7 GB RAM",
            mlx["prompt_eval_seconds"],
            mlx["decode_seconds"],
            mlx["wall_seconds"],
            "#115E59",
            "#14B8A6",
            "#0F766E",
            f'{fmt_min_sec(mlx["wall_seconds"])} ({mlx["wall_seconds"]:.0f}s)',
            f'−{cmp_["mlx_vs_gguf_mtp_wall_saved_pct"]:.1f}% vs MTP · −{cmp_["mlx_vs_gguf_dflash2_wall_saved_pct"]:.1f}% vs GGUF DFlash2',
        ),
        (
            "MLX 4-bit + DFlash2",
            "BF16 drafter · 86.6% acc · 229 ms/rd (1.72×) · 24.5 GB RAM",
            md["prompt_eval_seconds"],
            md_norm_dec,
            md_norm,
            "#5B21B6",
            "#8B5CF6",
            "#6D28D9",
            f'{fmt_min_sec(md_norm)} ({md_norm:.0f}s*)',
            f'+{cmp_["mlx_dflash2_vs_mlx_mtp_length_normalized_delta_pct"]:.1f}% vs MLX+MTP (norm @7.9K · {md["wall_seconds"]:.0f}s raw)',
        ),
        (
            "llama.cpp  GGUF + Native MTP",
            "Baseline · solid long decode, ~2× slower context read",
            gm["prompt_eval_seconds"],
            gm["decode_seconds"],
            gm["wall_seconds"],
            "#1E293B",
            "#64748B",
            "#334155",
            f'{fmt_min_sec(gm["wall_seconds"])} ({gm["wall_seconds"]:.0f}s)',
            "Baseline",
        ),
        (
            "llama.cpp  GGUF + DFlash2",
            "Won short chats (25.7 tok/s), regressed on long work",
            gd["prompt_eval_seconds"],
            gd["decode_seconds"],
            gd["wall_seconds"],
            "#7C2D12",
            "#EA580C",
            "#C2410C",
            f'{fmt_min_sec(gd["wall_seconds"])} ({gd["wall_seconds"]:.0f}s)',
            "2.2× slower (+65% vs MTP)",
        ),
    ]

    bars_svg = []
    y_starts = [42, 126, 210, 294]
    for (name, note, read_s, write_s, total_s, c_read, c_write, c_txt, time_lbl, delta_lbl), y in zip(bar_specs, y_starts):
        w_read = max(6.0, sw(read_s))
        w_write = sw(write_s)
        x_end = sx(read_s + write_s)
        halo_w = max(195, int(len(delta_lbl) * 7.6) + 20)
        bars_svg.append(
            f'<text x="{plot_left}" y="{y - 9}" fill="#111827" font-size="17" font-weight="700">{html.escape(name)}</text>'
        )
        bars_svg.append(
            f'<text x="{plot_right}" y="{y - 9}" text-anchor="end" fill="#6B7280" font-size="13.5">{html.escape(note)}</text>'
        )
        # Stacked Read (prefill) + Write (decode) bars — crisp flat editorial geometry
        bars_svg.append(
            f'<rect x="{plot_left}" y="{y}" width="{w_read}" height="28" rx="2" fill="{c_read}"/>'
        )
        bars_svg.append(
            f'<rect x="{plot_left + w_read + 2:.1f}" y="{y}" width="{max(4.0, w_write - 2):.1f}" height="28" rx="2" fill="{c_write}"/>'
        )
        # Clean paper backdrop behind direct value label so dashed gridlines never cross text
        bars_svg.append(
            f'<rect x="{x_end + 8:.1f}" y="{y - 3}" width="{halo_w}" height="36" fill="#FAF9F6"/>'
        )
        bars_svg.append(
            f'<text x="{x_end + 14:.1f}" y="{y + 13}" fill="{c_txt}" font-size="17" font-weight="800" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">{html.escape(time_lbl)}</text>'
        )
        bars_svg.append(
            f'<text x="{x_end + 14:.1f}" y="{y + 30}" fill="{c_txt if c_txt != "#334155" else "#6B7280"}" font-size="13.5" font-weight="800">{html.escape(delta_lbl)}</text>'
        )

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
    background: #FAF9F6;
    color: #111827;
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", "Inter", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .page {{
    width: 1080px;
    height: 1350px;
    padding: 46px 60px 38px 60px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .top-rule {{
    width: 56px;
    height: 4px;
    background: #0F766E;
    margin-bottom: 14px;
  }}
  .eyebrow {{
    font-size: 13.5px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #0F766E;
    margin-bottom: 8px;
  }}
  h1 {{
    font-size: 44px;
    line-height: 1.1;
    font-weight: 900;
    letter-spacing: -0.03em;
    color: #0F172A;
  }}
  h1 .pct {{
    color: #0F766E;
  }}
  .subtitle {{
    margin-top: 10px;
    font-size: 17px;
    line-height: 1.42;
    color: #4B5563;
  }}
  .section-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 1.5px solid #111827;
    padding-bottom: 7px;
    margin-bottom: 10px;
  }}
  .section-title {{
    font-size: 16.5px;
    font-weight: 800;
    color: #111827;
  }}
  .legend {{
    display: flex;
    align-items: center;
    gap: 18px;
    font-size: 13px;
    color: #4B5563;
    font-weight: 600;
  }}
  .sw {{
    display: inline-block;
    width: 12px;
    height: 12px;
    border-radius: 2px;
    margin-right: 6px;
    vertical-align: -1px;
  }}
  .chart-wrap {{
    width: 100%;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 15px;
  }}
  thead th {{
    text-align: left;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #6B7280;
    padding: 8px 8px 8px 0;
    border-bottom: 1.5px solid #D1D5DB;
  }}
  thead th.num, tbody td.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  tbody td {{
    padding: 10px 8px 10px 0;
    border-bottom: 1px solid #E5E7EB;
    color: #1F2937;
    vertical-align: middle;
  }}
  tbody tr.win td {{
    background: rgba(15, 118, 110, 0.06);
  }}
  tbody tr.win td:first-child {{
    padding-left: 10px;
    border-left: 3px solid #0F766E;
    font-weight: 800;
    color: #0F766E;
  }}
  tbody tr.win td.num {{
    font-weight: 700;
    color: #0F766E;
  }}
  tbody tr.dflash td:first-child {{
    padding-left: 10px;
    border-left: 3px solid #7C3AED;
    font-weight: 700;
    color: #5B21B6;
  }}
  tbody tr:not(.win):not(.dflash) td:first-child {{
    padding-left: 13px;
    font-weight: 700;
  }}
  .sub {{
    display: block;
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 12px;
    font-weight: 500;
    color: #6B7280;
    margin-top: 2px;
  }}
  .warn {{
    color: #C2410C !important;
    font-weight: 700;
  }}
  .purple {{
    color: #6D28D9 !important;
    font-weight: 700;
  }}
  .notes {{
    background: #F3F2EE;
    border-left: 3px solid #111827;
    padding: 15px 20px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    font-size: 14.2px;
    line-height: 1.44;
    color: #374151;
  }}
  .notes strong {{
    color: #111827;
  }}
  .footer {{
    padding-top: 12px;
    border-top: 1px solid #D1D5DB;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 13px;
    color: #6B7280;
  }}
  .footer strong {{
    color: #111827;
    font-weight: 700;
  }}
  .mono {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    color: #374151;
  }}
</style>
</head>
<body>
<div class="page">
  <!-- Editorial Header -->
  <div>
    <div class="top-rule"></div>
    <div class="eyebrow">Local LLM Benchmark &middot; Apple M5 Pro (16-Core GPU, 48 GB)</div>
    <h1>Cutting Local 27B AI Agent Latency<br/>by <span class="pct">26%–55%</span> on Apple M5 Pro</h1>
    <p class="subtitle">MLX 4-bit (Native MTP &amp; DFlash2) vs. llama.cpp on the exact same 173-turn, 12,545-token compression task (cold cache, factual recall verified; MLX+MTP leads every setup even normalized for equal output length).</p>
  </div>

  <!-- Figure 1: Stacked Read + Write Bar Chart -->
  <div>
    <div class="section-head">
      <div class="section-title">1. Total Time to Finish the Task (seconds, lower is better)</div>
      <div class="legend">
        <span><span class="sw" style="background:#1F2937;"></span>Darker: Read (prefill)</span>
        <span><span class="sw" style="background:#94A3B8;"></span>Lighter: Write (decode)</span>
      </div>
    </div>
    <div class="chart-wrap">
      <svg viewBox="0 0 960 376" width="960" height="376" xmlns="http://www.w3.org/2000/svg">
        {"".join(grid_svg)}
        {"".join(bars_svg)}
      </svg>
    </div>
  </div>

  <!-- Figure 2: Clean Editorial Summary Table -->
  <div>
    <div class="section-head" style="margin-bottom:4px;">
      <div class="section-title">2. Read vs. Write Speed, DFlash2 Ablation &amp; Short-Handoff Crossover</div>
      <div class="legend" style="font-weight:500;">MTP lift over plain GGUF ({ab["plain_gguf_decode_tok_s"]:.1f} tok/s): +{ab["speedup_pct"]:.1f}%</div>
    </div>
    <table>
      <thead>
        <tr>
          <th style="width:29%;">Backend Setup</th>
          <th class="num" style="width:18%;">Read (Prefill)</th>
          <th class="num" style="width:17%;">Write (Long)</th>
          <th class="num" style="width:18%;">Short Prompts</th>
          <th class="num" style="width:18%;">Long Total</th>
        </tr>
      </thead>
      <tbody>
        <tr class="win">
          <td>MLX 4-bit + Native MTP<span class="sub">mlx-vlm 0.8.1 &middot; 20.7 GB peak RAM</span></td>
          <td class="num">{mlx["prefill_tok_s"]:.0f} tok/s<span class="sub">{mlx["prompt_eval_seconds"]:.1f}s (1.91&times; &middot; &minus;48% wait)</span></td>
          <td class="num">{mlx["decode_tok_s"]:.1f} tok/s<span class="sub">86.6% &middot; 133ms/rd</span></td>
          <td class="num">{sh["mlx_4bit_mtp"]["median_wall_seconds"]:.2f}s<span class="sub">&minus;22.1% &middot; {sh["mlx_4bit_mtp"]["median_decode_tok_s"]:.1f} tok/s</span></td>
          <td class="num">{mlx["wall_seconds"]:.0f}s<span class="sub">&minus;26.1% / &minus;55.1%</span></td>
        </tr>
        <tr class="dflash">
          <td>MLX 4-bit + DFlash2<span class="sub">mlx-vlm 0.8.1 &middot; BF16 &middot; 24.5 GB RAM</span></td>
          <td class="num purple">{md["prefill_tok_s"]:.0f} tok/s<span class="sub">{md["prompt_eval_seconds"]:.1f}s (&minus;16% vs MTP)</span></td>
          <td class="num purple">{md["decode_tok_s"]:.1f} tok/s<span class="sub">86.6% &middot; 229ms/rd</span></td>
          <td class="num">{df["short_coding_512"]["greedy_t0"]["decode_tok_s"]:.1f} tok/s&dagger;<span class="sub">512t code &middot; {df["vision_webp"]["decode_tok_s"]:.1f} vis</span></td>
          <td class="num purple">{md_norm:.0f}s*<span class="sub">+10.4% norm &middot; {md["wall_seconds"]:.0f}s raw</span></td>
        </tr>
        <tr>
          <td>llama.cpp GGUF + MTP<span class="sub">b11671 &middot; Q4_K_M &middot; depth 3</span></td>
          <td class="num">{gm["prefill_tok_s"]:.0f} tok/s<span class="sub">{gm["prompt_eval_seconds"]:.1f}s</span></td>
          <td class="num">{gm["decode_tok_s"]:.1f} tok/s<span class="sub">native MTP</span></td>
          <td class="num">{sh["gguf_q4_k_m_mtp"]["median_wall_seconds"]:.2f}s<span class="sub">baseline &middot; {sh["gguf_q4_k_m_mtp"]["median_decode_tok_s"]:.1f} tok/s</span></td>
          <td class="num">{gm["wall_seconds"]:.0f}s<span class="sub">baseline</span></td>
        </tr>
        <tr>
          <td>llama.cpp GGUF + DFlash2<span class="sub">b11671 &middot; Q4_K_M &middot; depth 7</span></td>
          <td class="num">{gd["prefill_tok_s"]:.0f} tok/s<span class="sub">{gd["prompt_eval_seconds"]:.1f}s</span></td>
          <td class="num warn">{gd["decode_tok_s"]:.1f} tok/s<span class="sub">collapsed</span></td>
          <td class="num">{sh["gguf_q4_k_m_dflash2"]["median_wall_seconds"]:.2f}s<span class="sub">&minus;13.1% &middot; {sh["gguf_q4_k_m_dflash2"]["median_decode_tok_s"]:.1f} tok/s</span></td>
          <td class="num warn">{gd["wall_seconds"]:.0f}s<span class="sub">+65% vs MTP (2.2&times;)</span></td>
        </tr>
      </tbody>
    </table>
  </div>

  <!-- Plain-English Takeaway & Methodology Caption -->
  <div class="notes">
    <div><strong>Why MLX + MTP beats DFlash2 on both engines:</strong> In <code>mlx-vlm</code>, DFlash2 avoided <code>llama.cpp</code>&rsquo;s collapse (86.6% acc., 5.65 vs. 3.60 tok/rd), but Python BF16 drafter overhead (229 vs. 133 ms/rd, +3.8 GB RAM) left it <strong>10.4% slower</strong> length-normalized (<em>*7,908 out; &dagger;512t coding &amp; WebP checks, not paired handoffs</em>).</div>
    <div><strong>Production setup:</strong> Single-slot macOS <code>launchd</code> daemon, bounded 8 GB RAM-only prefix cache, authenticated localhost API, plus automated checks for tool calling, PNG/WebP vision, and 57 recalled ledger IDs.</div>
  </div>

  <!-- Minimal Source Footer -->
  <div class="footer">
    <div><strong>Ganeshkumar Marimuthu</strong> &middot; Controlled local telemetry (SHA-256 matched)</div>
    <div class="mono">github.com/mganesh1610/apple-silicon-mlx-mtp-benchmark</div>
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
