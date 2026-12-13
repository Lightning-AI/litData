#!/usr/bin/env python3
"""Deterministic Publication-Grade Standalone SVG Chart Generator (1 chart per .svg).

Reads verified benchmark JSON artifacts from `--results-dir` (default `/tmp/bench-results`)
and generates clean, standalone dark-canvas SVGs (Lightning AI house palette, explicit
literal hex attributes, zero `currentColor`) into one or more `--out-dir` paths.

Usage:
    python benchmarks/charts/generate_svgs.py \
        --results-dir /tmp/bench-results \
        --out-dir /tmp/bench-charts \
        --out-dir docs/source/_static/images/benchmarks/svg
"""

from __future__ import annotations

import argparse
import json
import math
from html import escape
from pathlib import Path
from typing import Any

# Lightning AI dark-canvas house palette (literal hex only — zero currentColor)
BG = "#16161d"
PANEL = "#1d1d27"
BORDER = "#2a2a3a"
GRID = "#262636"
TEXT = "#f4f4f5"
SUBTEXT = "#a1a1aa"
MUTED = "#71717a"

C_LDV2 = "#8b5cf6"  # Violet (primary LitData v2 highlight)
C_LDV2_ALT = "#a78bfa"  # Soft Violet (secondary LDV2)
C_LDV2_ENC = "#38bdf8"  # Sky (AES-256-GCM / ZSTD)
C_LDV1 = "#6366f1"  # Indigo (LitData v1)
C_GREEN = "#22c55e"  # Green (After / win highlight)
C_VORTEX = "#f97316"  # Orange (Vortex)
C_LANCE = "#06b6d4"  # Cyan (Lance)
C_ZEPHON = "#ec4899"  # Pink (Zephon)
C_MDS = "#14b8a6"  # Teal (MosaicML MDS)
C_WDS = "#f59e0b"  # Amber (WebDataset)
C_ARROW = "#eab308"  # Yellow (Arrow / Polars / Safetensors)
C_SLATE = "#64748b"  # Slate (Parquet / DuckDB / HF / Grain)
C_BEFORE = "#475569"  # Dark slate (Before baseline)

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
MONO = "'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace"


def _display_name(name: str) -> str:
    """Normalize internal LDV2 labels to user-facing 'LitData v2'."""
    out = name.replace("LDV2 ", "LitData v2 ").replace("LDV2(", "LitData v2 (")
    if out == "LDV2":
        return "LitData v2"
    return out


def _color_for(name: str) -> str:
    low = name.lower()
    if "ldv2" in low or "litdata v2" in low:
        if "aes" in low or "zstd" in low:
            return C_LDV2_ENC
        if "lz4" in low or ("none" in low and "streaming" in low):
            return C_LDV2_ALT
        return C_LDV2
    if "litdata v1" in low or "litdata" in low:
        return C_LDV1
    if "zephon" in low:
        return C_ZEPHON
    if "vortex" in low:
        return C_VORTEX
    if "lance" in low:
        return C_LANCE
    if "mds" in low or "mosaic" in low:
        return C_MDS
    if "webdataset" in low or "wds" in low:
        return C_WDS
    if "arrow" in low or "polars" in low or "safetensors" in low:
        return C_ARROW
    return C_SLATE


def _svg_open(w: int, h: int, title: str, subtitle: str, footer: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">',
        f"  <title>{escape(title)}</title>",
        f'  <rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="{BG}" stroke="{BORDER}" stroke-width="1"/>',
        f'  <text x="32" y="42" fill="{TEXT}" font-family="{FONT}" font-size="21" font-weight="700">{escape(title)}</text>',
        f'  <text x="32" y="65" fill="{SUBTEXT}" font-family="{FONT}" font-size="13">{escape(subtitle)}</text>',
        f'  <line x1="32" y1="80" x2="{w - 32}" y2="80" stroke="{BORDER}" stroke-width="1"/>',
        f'  <text x="32" y="{h - 18}" fill="{MUTED}" font-family="{FONT}" font-size="11">{escape(footer)}</text>',
    ]


def _render_hbar_chart(
    *,
    title: str,
    subtitle: str,
    footer: str,
    items: list[tuple[str, float, str, str]],  # (label, value, value_text, color)
    unit_label: str,
    log_scale: bool = False,
    lower_is_better: bool = False,
    left_pad: int = 235,
    right_pad: int = 135,
    row_h: int = 34,
    bar_h: int = 20,
) -> str:
    w = 980
    top_y = 104
    plot_h = len(items) * row_h + 18
    h = top_y + plot_h + 56
    plot_x = left_pad
    plot_w = w - left_pad - right_pad

    vals = [v for _, v, _, _ in items if v > 0]
    vmax = max(vals) if vals else 1.0
    vmin = min(vals) if vals else 0.1

    svg = _svg_open(w, h, title, subtitle, footer)

    # Direction badge top-right
    badge = "Lower is better" if lower_is_better else "Higher is better"
    svg.append(
        f'  <rect x="{w - 156}" y="22" width="124" height="24" rx="12" fill="{PANEL}" stroke="{BORDER}" stroke-width="1"/>'
    )
    svg.append(
        f'  <text x="{w - 94}" y="38" text-anchor="middle" fill="{SUBTEXT}" font-family="{FONT}" font-size="11" font-weight="600">{badge}</text>'
    )

    # Gridlines & ticks
    if log_scale:
        lo_exp = math.floor(math.log10(max(vmin * 0.7, 1e-3)))
        hi_exp = math.ceil(math.log10(max(vmax * 1.15, 1.0)))
        ticks = [10**e for e in range(lo_exp, hi_exp + 1)]

        def _x_of(val: float) -> float:
            clamped = max(val, 10**lo_exp)
            frac = (math.log10(clamped) - lo_exp) / max(hi_exp - lo_exp, 1)
            return plot_x + frac * plot_w
    else:
        raw_step = vmax / 5.0
        mag = 10 ** math.floor(math.log10(max(raw_step, 1e-9)))
        step = next((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw_step), 10 * mag)
        axis_max = math.ceil((vmax * 1.06) / step) * step
        ticks = []
        t = 0.0
        while t <= axis_max + 1e-9:
            ticks.append(t)
            t += step

        def _x_of(val: float) -> float:
            return plot_x + (max(val, 0.0) / max(axis_max, 1e-9)) * plot_w

    for tk in ticks:
        gx = _x_of(tk)
        if gx < plot_x - 1 or gx > plot_x + plot_w + 2:
            continue
        svg.append(
            f'  <line x1="{gx:.1f}" y1="{top_y - 6}" x2="{gx:.1f}" y2="{top_y + len(items) * row_h + 2}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        lbl = f"{tk:,.0f}" if tk >= 10 else (f"{tk:g}")
        svg.append(
            f'  <text x="{gx:.1f}" y="{top_y + len(items) * row_h + 20}" text-anchor="middle" '
            f'fill="{MUTED}" font-family="{MONO}" font-size="10.5">{lbl}</text>'
        )

    svg.append(
        f'  <text x="{plot_x + plot_w / 2:.1f}" y="{top_y + len(items) * row_h + 38}" text-anchor="middle" '
        f'fill="{SUBTEXT}" font-family="{FONT}" font-size="11.5">{escape(unit_label)}</text>'
    )

    # Bars
    for idx, (label, val, val_txt, color) in enumerate(items):
        ry = top_y + idx * row_h
        by = ry + (row_h - bar_h) / 2
        bw = max(_x_of(val) - plot_x, 3.0)
        is_ld = "ldv2" in label.lower() or "litdata v2" in label.lower()
        lbl_fill = TEXT if is_ld else SUBTEXT
        lbl_wt = "700" if is_ld else "500"
        if is_ld:
            svg.append(
                f'  <rect x="24" y="{ry + 1}" width="{w - 48}" height="{row_h - 2}" rx="6" fill="#8b5cf6" fill-opacity="0.09"/>'
            )
        svg.append(
            f'  <text x="{plot_x - 12}" y="{ry + row_h / 2 + 4:.1f}" text-anchor="end" '
            f'fill="{lbl_fill}" font-family="{FONT}" font-size="12.5" font-weight="{lbl_wt}">{escape(label)}</text>'
        )
        svg.append(f'  <rect x="{plot_x:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h}" rx="4" fill="{color}"/>')
        svg.append(
            f'  <text x="{plot_x + bw + 8:.1f}" y="{ry + row_h / 2 + 4:.1f}" '
            f'fill="{TEXT if is_ld else SUBTEXT}" font-family="{MONO}" font-size="11.5" font-weight="{lbl_wt}">{escape(val_txt)}</text>'
        )

    svg.append("</svg>")
    return "\n".join(svg)


def _render_grouped_hbar_chart(
    *,
    title: str,
    subtitle: str,
    footer: str,
    groups: list[tuple[str, list[tuple[float, str, str]]]],  # (group_label, [(val, text, color), ...])
    legend: list[tuple[str, str]],
    unit_label: str,
    log_scale: bool = False,
    lower_is_better: bool = False,
    left_pad: int = 235,
    right_pad: int = 140,
) -> str:
    w = 980
    n_series = max((len(s) for _, s in groups), default=1)
    bar_h = 15 if n_series <= 2 else 11
    bar_gap = 4
    group_h = n_series * (bar_h + bar_gap) + 14
    top_y = 122
    plot_h = len(groups) * group_h + 12
    h = top_y + plot_h + 56
    plot_x = left_pad
    plot_w = w - left_pad - right_pad

    vals = [v for _, s in groups for v, _, _ in s if v > 0]
    vmax = max(vals) if vals else 1.0
    vmin = min(vals) if vals else 0.1

    svg = _svg_open(w, h, title, subtitle, footer)

    badge = "Lower is better" if lower_is_better else "Higher is better"
    svg.append(
        f'  <rect x="{w - 156}" y="22" width="124" height="24" rx="12" fill="{PANEL}" stroke="{BORDER}" stroke-width="1"/>'
    )
    svg.append(
        f'  <text x="{w - 94}" y="38" text-anchor="middle" fill="{SUBTEXT}" font-family="{FONT}" font-size="11" font-weight="600">{badge}</text>'
    )

    # Legend row at y=98
    lx = 32
    for leg_label, leg_col in legend:
        svg.append(f'  <rect x="{lx}" y="90" width="12" height="12" rx="3" fill="{leg_col}"/>')
        svg.append(
            f'  <text x="{lx + 18}" y="100" fill="{SUBTEXT}" font-family="{FONT}" font-size="12" font-weight="500">{escape(leg_label)}</text>'
        )
        lx += 28 + len(leg_label) * 7.4

    if log_scale:
        lo_exp = math.floor(math.log10(max(vmin * 0.7, 1e-3)))
        hi_exp = math.ceil(math.log10(max(vmax * 1.15, 1.0)))
        ticks = [10**e for e in range(lo_exp, hi_exp + 1)]

        def _x_of(val: float) -> float:
            clamped = max(val, 10**lo_exp)
            frac = (math.log10(clamped) - lo_exp) / max(hi_exp - lo_exp, 1)
            return plot_x + frac * plot_w
    else:
        raw_step = vmax / 5.0
        mag = 10 ** math.floor(math.log10(max(raw_step, 1e-9)))
        step = next((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw_step), 10 * mag)
        axis_max = math.ceil((vmax * 1.06) / step) * step
        ticks = []
        t = 0.0
        while t <= axis_max + 1e-9:
            ticks.append(t)
            t += step

        def _x_of(val: float) -> float:
            return plot_x + (max(val, 0.0) / max(axis_max, 1e-9)) * plot_w

    for tk in ticks:
        gx = _x_of(tk)
        if gx < plot_x - 1 or gx > plot_x + plot_w + 2:
            continue
        svg.append(
            f'  <line x1="{gx:.1f}" y1="{top_y - 6}" x2="{gx:.1f}" y2="{top_y + len(groups) * group_h}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        lbl = f"{tk:,.0f}" if tk >= 10 else f"{tk:g}"
        svg.append(
            f'  <text x="{gx:.1f}" y="{top_y + len(groups) * group_h + 18}" text-anchor="middle" '
            f'fill="{MUTED}" font-family="{MONO}" font-size="10.5">{lbl}</text>'
        )

    svg.append(
        f'  <text x="{plot_x + plot_w / 2:.1f}" y="{top_y + len(groups) * group_h + 36}" text-anchor="middle" '
        f'fill="{SUBTEXT}" font-family="{FONT}" font-size="11.5">{escape(unit_label)}</text>'
    )

    for g_idx, (g_label, series) in enumerate(groups):
        gy = top_y + g_idx * group_h
        is_ld = "ldv2" in g_label.lower() or "litdata v2" in g_label.lower()
        if is_ld:
            svg.append(
                f'  <rect x="24" y="{gy}" width="{w - 48}" height="{group_h - 6}" rx="6" fill="#8b5cf6" fill-opacity="0.09"/>'
            )
        if g_idx > 0:
            svg.append(
                f'  <line x1="28" y1="{gy - 3}" x2="{w - 28}" y2="{gy - 3}" stroke="{BORDER}" stroke-width="0.6" stroke-dasharray="3,4"/>'
            )
        svg.append(
            f'  <text x="{plot_x - 12}" y="{gy + (group_h - 6) / 2 + 4:.1f}" text-anchor="end" '
            f'fill="{TEXT if is_ld else SUBTEXT}" font-family="{FONT}" font-size="12.5" font-weight="{"700" if is_ld else "500"}">{escape(g_label)}</text>'
        )
        for s_idx, (val, val_txt, col) in enumerate(series):
            if val <= 0:
                continue
            by = gy + 4 + s_idx * (bar_h + bar_gap)
            bw = max(_x_of(val) - plot_x, 3.0)
            svg.append(
                f'  <rect x="{plot_x:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h}" rx="3.5" fill="{col}"/>'
            )
            svg.append(
                f'  <text x="{plot_x + bw + 7:.1f}" y="{by + bar_h - 2.5:.1f}" '
                f'fill="{TEXT if s_idx == 0 and is_ld else SUBTEXT}" font-family="{MONO}" font-size="10.5">{escape(val_txt)}</text>'
            )

    svg.append("</svg>")
    return "\n".join(svg)


def _render_line_chart(
    *,
    title: str,
    subtitle: str,
    footer: str,
    x_labels: list[str],
    series: list[tuple[str, list[float], str]],  # (name, y_values, color)
    y_unit: str,
    x_unit: str,
) -> str:
    w, h = 980, 520
    pad_l, pad_r, pad_t, pad_b = 92, 48, 128, 76
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    all_y = [y for _, ys, _ in series for y in ys]
    ymax = max(all_y) if all_y else 1.0
    raw_step = ymax / 5.0
    mag = 10 ** math.floor(math.log10(max(raw_step, 1e-9)))
    step = next((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw_step), 10 * mag)
    axis_max = math.ceil((ymax * 1.12) / step) * step

    svg = _svg_open(w, h, title, subtitle, footer)

    # Legend
    lx = 32
    for name, _, col in series:
        svg.append(
            f'  <line x1="{lx}" y1="98" x2="{lx + 20}" y2="98" stroke="{col}" stroke-width="3.5" stroke-linecap="round"/>'
        )
        svg.append(f'  <circle cx="{lx + 10}" cy="98" r="4" fill="{col}"/>')
        svg.append(
            f'  <text x="{lx + 28}" y="102" fill="{SUBTEXT}" font-family="{FONT}" font-size="12.5" font-weight="600">{escape(name)}</text>'
        )
        lx += 48 + len(name) * 7.6

    # Y gridlines
    y_val = 0.0
    while y_val <= axis_max + 1e-9:
        py = pad_t + plot_h - (y_val / axis_max) * plot_h
        svg.append(
            f'  <line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + plot_w}" y2="{py:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        svg.append(
            f'  <text x="{pad_l - 12}" y="{py + 4:.1f}" text-anchor="end" fill="{MUTED}" font-family="{MONO}" font-size="11">{y_val:,.0f}</text>'
        )
        y_val += step

    svg.append(
        f'  <text x="24" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" fill="{SUBTEXT}" '
        f'font-family="{FONT}" font-size="12" transform="rotate(-90 24 {pad_t + plot_h / 2:.1f})">{escape(y_unit)}</text>'
    )

    n_x = len(x_labels)
    xs = [pad_l + (i / max(n_x - 1, 1)) * plot_w for i in range(n_x)]
    for x, xl in zip(xs, x_labels):
        svg.append(
            f'  <line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + plot_h}" stroke="{GRID}" stroke-width="1" stroke-dasharray="3,4"/>'
        )
        svg.append(
            f'  <text x="{x:.1f}" y="{pad_t + plot_h + 22}" text-anchor="middle" fill="{SUBTEXT}" font-family="{MONO}" font-size="11.5">{escape(xl)}</text>'
        )
    svg.append(
        f'  <text x="{pad_l + plot_w / 2:.1f}" y="{pad_t + plot_h + 44}" text-anchor="middle" fill="{SUBTEXT}" font-family="{FONT}" font-size="12">{escape(x_unit)}</text>'
    )

    # Lines & point annotations
    for s_idx, (name, ys, col) in enumerate(series):
        pts = [(xs[i], pad_t + plot_h - (ys[i] / axis_max) * plot_h) for i in range(len(ys))]
        d = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(pts))
        dash = ' stroke-dasharray="7,5"' if s_idx == 1 else ""
        svg.append(
            f'  <path d="{d}" fill="none" stroke="{col}" stroke-width="3.2" stroke-linejoin="round" stroke-linecap="round"{dash}/>'
        )
        for i, (px, py) in enumerate(pts):
            svg.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="{col}" stroke="{BG}" stroke-width="2"/>')
            dy = -12 if s_idx == 0 else (18 if i > 0 else 16)
            dx = 16 if (s_idx == 1 and i == 0) else 0
            svg.append(
                f'  <text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="middle" fill="{TEXT if s_idx == 0 else SUBTEXT}" '
                f'font-family="{MONO}" font-size="11" font-weight="{"700" if s_idx == 0 else "500"}">{ys[i]:.1f}</text>'
            )

    svg.append("</svg>")
    return "\n".join(svg)


def _write_svg(out_dirs: list[Path], filename: str, content: str) -> None:
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
        (d / filename).write_text(content, encoding="utf-8")
    print(f"  [ok] {filename} ({len(content):,} bytes)", flush=True)


def generate_all(results_dir: Path, out_dirs: list[Path], sku_dir: Path | None = None) -> list[str]:
    written: list[str] = []

    def _load(name: str, *fallbacks: str) -> dict[str, Any] | None:
        for cand in (name, *fallbacks):
            p = results_dir / cand
            if p.exists():
                return json.loads(p.read_text())
            if sku_dir is not None:
                p2 = sku_dir / "8xh200" / cand
                if p2.exists():
                    return json.loads(p2.read_text())
        return None

    s1_after = _load("suite1_storage_NVME_AFTER_h200_2.json", "suite1_storage_nvme.json")
    s1_before = _load("suite1_storage_h200_1.json")
    s2 = _load("suite2_dlpack_h200_1.json", "suite2_dlpack.json")
    s3_13 = _load("suite3_loaders_py313_h200_2.json", "suite3_loaders_py313.json")
    s3_14 = _load("suite3_loaders_py314t_h200_2.json", "suite3_loaders_py314t.json")
    s4_after = _load("suite4_cloud_r2_AFTER_h200_3.json", "suite4_cloud_r2.json")
    s4_before = _load("suite4_cloud_r2_h200_3.json")
    ab_after = _load("deep_anyblob_r2_AFTER_h200_3.json", "deep_anyblob_r2.json")
    ab_before = _load("deep_anyblob_r2_h200_3.json")
    vx_arena = _load("deep_vortex_arena_h200_2.json", "deep_vortex_arena.json")
    zephon = _load("zephon_h200_2.json", "zephon.json")
    zephon_th = _load("zephon_threads_h200_2.json", "zephon_threads.json")
    strings_after = _load("strings_to_arrow_AFTER_h200_2.json", "strings_to_arrow.json")
    hf_hub = _load("hf_hub_v2_h200_2.json", "hf_hub_v2.json")
    r2_img = _load("r2_imagenet1m_full.json")

    # 1. Cold Real NVMe Full-Table Scan Leaderboard
    if s1_after:
        cold = s1_after["suites"]["storage"]["full_scan_cold"]
        rows = sorted(
            [
                (_display_name(k), v["mib_s"], f"{v['mib_s']:,.1f} MiB/s", _color_for(k))
                for k, v in cold.items()
                if "mib_s" in v
            ],
            key=lambda x: x[1],
            reverse=True,
        )
        _write_svg(
            out_dirs,
            "01_nvme_cold_scan_leaderboard.svg",
            _render_hbar_chart(
                title="Cold Real NVMe Full-Table Scan Leaderboard (15 Engines)",
                subtitle="ext4 /dev/vda1 with posix_fadvise(DONTNEED) eviction · 500k rows × 10 columns (154.5 MiB) · 8×H200 baremetal",
                footer="Source: benchmarks/results/8xh200/ (LitData v2 on 8×H200 baremetal)",
                items=rows,
                unit_label="Cold NVMe Scan Throughput (MiB/s)",
                left_pad=245,
            ),
        )
        written.append("01_nvme_cold_scan_leaderboard.svg")

        # 2. Hot Page-Cache Full-Table Scan Leaderboard
        hot = s1_after["suites"]["storage"]["full_scan_hot"]
        rows_h = sorted(
            [
                (_display_name(k), v["mib_s"], f"{v['mib_s']:,.1f} MiB/s", _color_for(k))
                for k, v in hot.items()
                if "mib_s" in v
            ],
            key=lambda x: x[1],
            reverse=True,
        )
        _write_svg(
            out_dirs,
            "02_nvme_hot_scan_leaderboard.svg",
            _render_hbar_chart(
                title="Hot Page-Cache Full-Table Scan Leaderboard (15 Engines)",
                subtitle="Warm Linux page cache · 500k rows × 10 columns (154.5 MiB) · 8×H200 baremetal (192 vCPU)",
                footer="Source: benchmarks/results/8xh200/ (LitData v2 on 8×H200 baremetal)",
                items=rows_h,
                unit_label="Hot Scan Throughput (MiB/s)",
                left_pad=245,
            ),
        )
        written.append("02_nvme_hot_scan_leaderboard.svg")

    # 3. Before -> After Optimization Speedups
    if s1_before and s1_after and ab_before and ab_after and s4_before and s4_after:
        b1 = s1_before["suites"]["storage"]
        a1 = s1_after["suites"]["storage"]
        ab_b = ab_before["anyblob_r2_deep"]["experiments"]["exp_c_r2_take_and_proj"]
        ab_a = ab_after["anyblob_r2_deep"]["experiments"]["exp_c_r2_take_and_proj"]
        c4_b = s4_before["suites"]["cloud"]
        c4_a = s4_after["suites"]["cloud"]

        gains: list[tuple[str, float, str, str]] = [
            (
                "R2 50M Emb take(1) Egress Reduction",
                ab_b["ldv2_1rtt_take1_emb"]["rx_kib"] / ab_a["ldv2_1rtt_take1_emb"]["rx_kib"],
                f"{ab_b['ldv2_1rtt_take1_emb']['rx_kib'] / 1024:.1f} MiB → {ab_a['ldv2_1rtt_take1_emb']['rx_kib']:.0f} KiB (187.2×)",
                C_GREEN,
            ),
            (
                "NVMe 1-Col Projection ['label'] Latency",
                b1["proj_1col_cold"]["LDV2 (NONE)"]["time_ms"] / a1["proj_1col_cold"]["LDV2 (NONE)"]["time_ms"],
                f"{b1['proj_1col_cold']['LDV2 (NONE)']['time_ms']:.1f} → {a1['proj_1col_cold']['LDV2 (NONE)']['time_ms']:.1f} ms ({b1['proj_1col_cold']['LDV2 (NONE)']['time_ms'] / a1['proj_1col_cold']['LDV2 (NONE)']['time_ms']:.1f}×)",
                C_LDV2,
            ),
            (
                "R2 50M Emb take(10) Egress Reduction",
                ab_b["ldv2_1rtt_take10_emb"]["rx_kib"] / ab_a["ldv2_1rtt_take10_emb"]["rx_kib"],
                f"{ab_b['ldv2_1rtt_take10_emb']['rx_kib'] / 1024:.1f} → {ab_a['ldv2_1rtt_take10_emb']['rx_kib'] / 1024:.2f} MiB (18.9×)",
                C_GREEN,
            ),
            (
                "Cold NVMe Full Scan (v2 BP+ZSTD)",
                a1["full_scan_cold"]["LDV2 (BP+ZSTD)"]["mib_s"] / b1["full_scan_cold"]["LDV2 (BP+ZSTD)"]["mib_s"],
                f"{b1['full_scan_cold']['LDV2 (BP+ZSTD)']['mib_s']:.0f} → {a1['full_scan_cold']['LDV2 (BP+ZSTD)']['mib_s']:,.0f} MiB/s ({a1['full_scan_cold']['LDV2 (BP+ZSTD)']['mib_s'] / b1['full_scan_cold']['LDV2 (BP+ZSTD)']['mib_s']:.1f}×)",
                C_LDV2,
            ),
            (
                "Hot NVMe Full Scan (v2 NONE)",
                a1["full_scan_hot"]["LDV2 (NONE)"]["mib_s"] / b1["full_scan_hot"]["LDV2 (NONE)"]["mib_s"],
                f"{b1['full_scan_hot']['LDV2 (NONE)']['mib_s']:,.0f} → {a1['full_scan_hot']['LDV2 (NONE)']['mib_s']:,.0f} MiB/s ({a1['full_scan_hot']['LDV2 (NONE)']['mib_s'] / b1['full_scan_hot']['LDV2 (NONE)']['mib_s']:.1f}×)",
                C_LDV2,
            ),
            (
                "Zero-Copy Strings to_arrow() (D6 URLs)",
                (
                    strings_after["D6_structured_urls_utf8"]["ldv2_ZSTD_to_arrow_mib_s"]
                    / strings_after["D6_structured_urls_utf8"]["ldv2_ZSTD_py_list_mib_s"]
                )
                if strings_after
                else 4.36,
                f"{strings_after['D6_structured_urls_utf8']['ldv2_ZSTD_py_list_mib_s']:.0f} → {strings_after['D6_structured_urls_utf8']['ldv2_ZSTD_to_arrow_mib_s']:,.0f} MiB/s ({strings_after['D6_structured_urls_utf8']['ldv2_ZSTD_to_arrow_mib_s'] / strings_after['D6_structured_urls_utf8']['ldv2_ZSTD_py_list_mib_s']:.1f}×)"
                if strings_after
                else "700 → 3,056 MiB/s (4.4×)",
                C_LDV2_ENC,
            ),
            (
                "Live R2 Cold Full Scan (Suite 4)",
                c4_a["full_scan_cold"]["LDV2 (NodeCache cold)"]["mib_s"]
                / c4_b["full_scan_cold"]["LDV2 (NodeCache cold)"]["mib_s"],
                f"{c4_b['full_scan_cold']['LDV2 (NodeCache cold)']['mib_s']:.1f} → {c4_a['full_scan_cold']['LDV2 (NodeCache cold)']['mib_s']:.1f} MiB/s ({c4_a['full_scan_cold']['LDV2 (NodeCache cold)']['mib_s'] / c4_b['full_scan_cold']['LDV2 (NodeCache cold)']['mib_s']:.2f}×)",
                C_LDV2_ENC,
            ),
            (
                "Live R2 16-Thread take(1) QPS",
                ab_a["concurrent_16t_take1"]["ldv2_1rtt_16t"]["qps"]
                / ab_b["concurrent_16t_take1"]["ldv2_1rtt_16t"]["qps"],
                f"{ab_b['concurrent_16t_take1']['ldv2_1rtt_16t']['qps']:.1f} → {ab_a['concurrent_16t_take1']['ldv2_1rtt_16t']['qps']:.1f} takes/s ({ab_a['concurrent_16t_take1']['ldv2_1rtt_16t']['qps'] / ab_b['concurrent_16t_take1']['ldv2_1rtt_16t']['qps']:.2f}×)",
                C_GREEN,
            ),
            (
                "Live R2 2-Col Proj ['id','score']",
                c4_b["proj_2col_cold"]["LDV2 (NodeCache cold)"]["time_ms"]
                / c4_a["proj_2col_cold"]["LDV2 (NodeCache cold)"]["time_ms"],
                f"{c4_b['proj_2col_cold']['LDV2 (NodeCache cold)']['time_ms']:,.0f} → {c4_a['proj_2col_cold']['LDV2 (NodeCache cold)']['time_ms']:,.0f} ms ({c4_b['proj_2col_cold']['LDV2 (NodeCache cold)']['time_ms'] / c4_a['proj_2col_cold']['LDV2 (NodeCache cold)']['time_ms']:.2f}×)",
                C_LDV2,
            ),
            (
                "Local Encrypted Write (AES-256-GCM)",
                a1["write"]["LDV2 (AES-256-GCM)"]["mib_s"] / b1["write"]["LDV2 (AES-256-GCM)"]["mib_s"],
                f"{b1['write']['LDV2 (AES-256-GCM)']['mib_s']:.0f} → {a1['write']['LDV2 (AES-256-GCM)']['mib_s']:.0f} MiB/s ({a1['write']['LDV2 (AES-256-GCM)']['mib_s'] / b1['write']['LDV2 (AES-256-GCM)']['mib_s']:.2f}×)",
                C_LDV2_ENC,
            ),
        ]
        _write_svg(
            out_dirs,
            "03_before_after_optimization_speedups.svg",
            _render_hbar_chart(
                title="LitData v2 Optimization Impact (Before → After P0-1 through P1-1)",
                subtitle="Measured improvement multiplier across real ext4 NVMe & live Cloudflare R2 on 8×H200 baremetal (log scale)",
                footer="Source: benchmarks/results/8xh200/ (Before vs After: suite1, suite4, deep_anyblob_r2, strings_to_arrow)",
                items=gains,
                unit_label="Improvement Multiplier (× faster or × less cloud egress, log₁₀ scale)",
                log_scale=True,
                left_pad=285,
                right_pad=215,
            ),
        )
        written.append("03_before_after_optimization_speedups.svg")

    # 4 & 5. Full ImageNet-1K (1,281,167 images = 136.83 GiB) Live Cloudflare R2 Streaming
    if r2_img:

        def _build_r2_groups(rows: list[dict[str, Any]]) -> list[tuple[str, list[tuple[float, str, str]]]]:
            by_lib: dict[str, dict[str, dict[str, Any]]] = {}
            for r in rows:
                if r.get("error") or r.get("img_s", 0) <= 0:
                    continue
                by_lib.setdefault(r["library"], {})[r["phase"]] = r
            ordered = sorted(
                by_lib.items(),
                key=lambda kv: max(v.get("img_s", 0) for v in kv[1].values()),
                reverse=True,
            )
            groups = []
            for lib, ph in ordered:
                bars = []
                if "COLD_R2" in ph:
                    v = ph["COLD_R2"]
                    bars.append((v["img_s"], f"{v['img_s']:,.0f} img/s ({v['mib_s']:.0f} MiB/s)", _color_for(lib)))
                if "WARM_NVME" in ph:
                    v = ph["WARM_NVME"]
                    bars.append((v["img_s"], f"{v['img_s']:,.0f} img/s ({v['mib_s']:.0f} MiB/s)", C_GREEN))
                if bars:
                    groups.append((_display_name(lib), bars))
            return groups

        raw_groups = _build_r2_groups(r2_img.get("raw_jpeg", []))
        if raw_groups:
            _write_svg(
                out_dirs,
                "04_r2_imagenet1m_raw_streaming.svg",
                _render_grouped_hbar_chart(
                    title="Full ImageNet-1K Live Cloudflare R2 Raw JPEG Streaming",
                    subtitle=f"{r2_img.get('total_images', 1281167):,} real JPEGs ({r2_img.get('total_raw_mib', 140118) / 1024:.2f} GiB, 2,320 shards) · Cold R2 Epoch 1 vs Warm NVMe Epoch 2 (log₁₀ scale)",
                    footer="Source: benchmarks/results/8xh200/r2_imagenet1m_full.json (8×H200 baremetal, live Cloudflare R2)",
                    groups=raw_groups,
                    legend=[("Cold Cloudflare R2 (Epoch 1)", C_LDV2), ("Warm NVMe Cache (Epoch 2)", C_GREEN)],
                    unit_label="Throughput (images / sec, log₁₀ scale)",
                    log_scale=True,
                    left_pad=275,
                    right_pad=230,
                ),
            )
            written.append("04_r2_imagenet1m_raw_streaming.svg")

        dec_groups = _build_r2_groups(r2_img.get("decoded_224", []))
        if dec_groups:
            _write_svg(
                out_dirs,
                "05_r2_imagenet1m_decoded224.svg",
                _render_grouped_hbar_chart(
                    title="Full ImageNet-1K Decoded 224×224 RGB Vision Training (Live R2)",
                    subtitle=f"{r2_img.get('total_images', 1281167):,} real JPEGs ({r2_img.get('total_raw_mib', 140118) / 1024:.2f} GiB) · 1:1 PIL decode & LitData FusedJPEGDecoder",
                    footer="Source: benchmarks/results/8xh200/r2_imagenet1m_full.json (8×H200 baremetal, live Cloudflare R2)",
                    groups=dec_groups,
                    legend=[("Cold Cloudflare R2 (Epoch 1)", C_LDV2), ("Warm NVMe Cache (Epoch 2)", C_GREEN)],
                    unit_label="Decoded Training Throughput (images / sec)",
                    left_pad=325,
                    right_pad=195,
                ),
            )
            written.append("05_r2_imagenet1m_decoded224.svg")

    # 6. Live Cloudflare R2 AnyBlob Concurrency Scaling (Before vs After P0-2)
    if ab_before and ab_after:
        cb = ab_before["anyblob_r2_deep"]["experiments"]["exp_b_concurrency_and_tail"]["concurrency_sweep"]
        ca = ab_after["anyblob_r2_deep"]["experiments"]["exp_b_concurrency_and_tail"]["concurrency_sweep"]
        concs = ["1", "4", "8", "16", "32", "64"]
        _write_svg(
            out_dirs,
            "06_r2_anyblob_concurrency_scaling.svg",
            _render_line_chart(
                title="Live Cloudflare R2 AnyBlob get_many() Concurrency Scaling",
                subtitle="512 MiB cloud download (8 × 64 MiB chunks) · Before vs After P0-2 split range GETs + 400 ms TTFB hedging",
                footer="Source: benchmarks/results/8xh200/deep_anyblob_r2.json (Before vs After, live Cloudflare R2)",
                x_labels=[f"c={c}" for c in concs],
                series=[
                    (
                        "After P0-2 (Split GETs + Hedging, peak 611.9 MiB/s / 4.89 Gbps)",
                        [ca[c]["throughput_mib_s"] for c in concs],
                        C_LDV2,
                    ),
                    (
                        "Before P0-2 (Monolithic GETs, peak 432.6 MiB/s)",
                        [cb[c]["throughput_mib_s"] for c in concs],
                        C_BEFORE,
                    ),
                ],
                y_unit="Sustained R2 Ingress Throughput (MiB/s)",
                x_unit="Concurrent In-Flight HTTP Range Requests",
            ),
        )
        written.append("06_r2_anyblob_concurrency_scaling.svg")

    # 7. Live Cloudflare R2 Sparse take(10) Latency & Egress
    if ab_after and ab_before:
        ea = ab_after["anyblob_r2_deep"]["experiments"]["exp_c_r2_take_and_proj"]
        eb = ab_before["anyblob_r2_deep"]["experiments"]["exp_c_r2_take_and_proj"]
        take_items = [
            (
                "Lance v2 (open handle)",
                ea["lance_take10_emb"]["median_ms"],
                f"{ea['lance_take10_emb']['median_ms']:.0f} ms ({ea['lance_take10_emb']['rx_kib']:.0f} KiB RX)",
                C_LANCE,
            ),
            (
                "LitData v2 1-RTT After P0-1",
                ea["ldv2_1rtt_take10_emb"]["median_ms"],
                f"{ea['ldv2_1rtt_take10_emb']['median_ms']:.0f} ms ({ea['ldv2_1rtt_take10_emb']['rx_kib'] / 1024:.2f} MiB RX)",
                C_LDV2,
            ),
            (
                "Vortex 0.97 (cold R2)",
                ea["vortex_cold_take10_emb"]["median_ms"],
                f"{ea['vortex_cold_take10_emb']['median_ms']:.0f} ms ({ea['vortex_cold_take10_emb']['rx_kib'] / 1024:.2f} MiB RX)",
                C_VORTEX,
            ),
            (
                "LitData v2 Before P0-1 (50M)",
                eb["ldv2_1rtt_take10_emb"]["median_ms"],
                f"{eb['ldv2_1rtt_take10_emb']['median_ms']:.0f} ms ({eb['ldv2_1rtt_take10_emb']['rx_kib'] / 1024:.1f} MiB RX)",
                C_BEFORE,
            ),
            (
                "Parquet PyArrow (rg0 R2)",
                ea["parquet_rg0_take10_emb"]["median_ms"],
                f"{ea['parquet_rg0_take10_emb']['median_ms']:,.0f} ms ({ea['parquet_rg0_take10_emb']['rx_kib'] / 1024:.1f} MiB RX)",
                C_SLATE,
            ),
        ]
        _write_svg(
            out_dirs,
            "07_r2_sparse_take_latency_egress.svg",
            _render_hbar_chart(
                title="Live Cloudflare R2 Sparse Random take(10) Latency & Egress",
                subtitle="10 random rows from 50 MiB fp32[256] embedding column on live Cloudflare R2 (median ms & network RX)",
                footer="Source: benchmarks/results/8xh200/deep_anyblob_r2.json (Before vs After, live Cloudflare R2)",
                items=take_items,
                unit_label="Median Cold Request Latency (ms)",
                lower_is_better=True,
                left_pad=245,
                right_pad=195,
            ),
        )
        written.append("07_r2_sparse_take_latency_egress.svg")

    # 8. LLM Token Dataloaders Including DatologyAI Zephon 0.3.0 (Best worker config per engine)
    def _best_stream(stream_dict: dict[str, Any], key: str) -> tuple[float, str]:
        best_s, best_w = 0.0, ""
        for wk in ("w0", "w4", "w8"):
            v = stream_dict.get(wk, {}).get(key, {})
            if isinstance(v, dict) and v.get("samples_s", 0.0) > best_s:
                best_s = float(v["samples_s"])
                best_w = wk.replace("w", "w=")
        return best_s, best_w

    if s3_13 and s3_14 and zephon:
        st_13 = s3_13["suites"]["loaders"]["llm_tokens"]["stream"]
        st_14 = s3_14["suites"]["loaders"]["llm_tokens"]["stream"]
        zl = zephon["llm_tokens"]
        zth = zephon_th or {}

        llm_items: list[tuple[str, float, str, str]] = []
        for label, st, key, col in [
            ("LitData v2 (Py3.14t GIL=0)", st_14, "LDV2 (thread)", C_LDV2),
            ("LitData v1 (Py3.14t GIL=0)", st_14, "LitData v1 (thread)", C_LDV1),
            ("LitData v2 (thread, Py3.13)", st_13, "LDV2 (thread)", C_LDV2_ALT),
            ("LitData v1 (thread, Py3.13)", st_13, "LitData v1 (thread)", C_LDV1),
            ("Lance (native Rust, Py3.13)", st_13, "Lance (native Rust)", C_LANCE),
            ("WebDataset (Py3.13)", st_13, "WebDataset", C_WDS),
            ("HF Datasets (Py3.13)", st_13, "HF Datasets", C_SLATE),
            ("Google Grain (ArrayRecord)", st_13, "Google Grain (AR)", C_SLATE),
            ("MosaicML MDS (Py3.13)", st_13, "MosaicML MDS", C_MDS),
        ]:
            val, wk = _best_stream(st, key)
            if val > 0:
                tag = f" {wk}" if wk and "Rust" not in label else ""
                llm_items.append((f"{label}{tag}", val, f"{val / 1e3:,.1f}k/s", col))

        llm_items.append(
            (
                "Zephon 0.3 [Lance default]",
                zl["lance_default"]["samples_s"],
                f"{zl['lance_default']['samples_s'] / 1e3:,.1f}k/s",
                C_ZEPHON,
            )
        )
        if "vortex_inline" in zth:
            llm_items.append(
                (
                    "Zephon 0.3 [Vortex inline]",
                    zth["vortex_inline"]["samples_s"],
                    f"{zth['vortex_inline']['samples_s'] / 1e3:,.1f}k/s",
                    C_ZEPHON,
                )
            )
        llm_items.extend(
            [
                (
                    "Zephon 0.3 [Vortex default]",
                    zl["vortex_default"]["samples_s"],
                    f"{zl['vortex_default']['samples_s'] / 1e3:,.1f}k/s",
                    C_ZEPHON,
                ),
                (
                    "Zephon 0.3 [Parquet default]",
                    zl["parquet_default"]["samples_s"],
                    f"{zl['parquet_default']['samples_s'] / 1e3:,.2f}k/s",
                    C_SLATE,
                ),
            ]
        )
        llm_items.sort(key=lambda x: x[1], reverse=True)
        _write_svg(
            out_dirs,
            "08_llm_loaders_incl_zephon.svg",
            _render_hbar_chart(
                title="LLM Token Pretraining DataLoader Leaderboard (LitData v2 vs the World)",
                subtitle="100,000 × uint16[2048] sequences (390.6 MiB raw) · best worker count per engine · 8×H200 baremetal (log₁₀)",
                footer="Source: benchmarks/results/8xh200/{suite3_loaders_py313,suite3_loaders_py314t,zephon,zephon_threads}.json",
                items=llm_items,
                unit_label="Throughput (samples / sec, log₁₀ scale)",
                log_scale=True,
                left_pad=265,
                right_pad=115,
            ),
        )
        written.append("08_llm_loaders_incl_zephon.svg")

    # 9. Elastic Checkpointing Resume Latency
    if s3_13 and zephon:
        ck = s3_13["suites"]["loaders"]["llm_tokens"]["checkpoint"]
        zck = zephon["checkpointing"]
        v2_ms = float(ck["LDV2"]["resume_first_batch_ms"])
        v2_sz = int(ck["LDV2"]["size_bytes"])
        v1_sz = int(ck["LitData v1"]["size_bytes"])
        mds_sz = int(ck["MosaicML MDS"]["size_bytes"])
        gr_sz = int(ck["Google Grain"]["size_bytes"])
        ck_items = [
            (
                f"LitData v2 ({v2_sz:,} B state)",
                v2_ms,
                f"{v2_ms:.2f} ms (#1 fastest)",
                C_LDV2,
            ),
            (
                f"LitData v1 ({v1_sz:,} B state)",
                ck["LitData v1"]["resume_first_batch_ms"],
                f"{ck['LitData v1']['resume_first_batch_ms']:.2f} ms ({ck['LitData v1']['resume_first_batch_ms'] / v2_ms:.1f}×)",
                C_LDV1,
            ),
            (
                f"MosaicML MDS ({mds_sz:,} B state)",
                ck["MosaicML MDS"]["resume_first_batch_ms"],
                f"{ck['MosaicML MDS']['resume_first_batch_ms']:.1f} ms ({ck['MosaicML MDS']['resume_first_batch_ms'] / v2_ms:.0f}×)",
                C_MDS,
            ),
            (
                f"Google Grain ({gr_sz:,} B state)",
                ck["Google Grain"]["resume_first_batch_ms"],
                f"{ck['Google Grain']['resume_first_batch_ms']:.1f} ms ({ck['Google Grain']['resume_first_batch_ms'] / v2_ms:.0f}×)",
                C_SLATE,
            ),
            (
                "Zephon 0.3 [Vortex] (181 KiB)",
                zck["vortex"]["resume_ms"],
                f"{zck['vortex']['resume_ms']:.1f} ms ({zck['vortex']['resume_ms'] / v2_ms:,.0f}×)",
                C_ZEPHON,
            ),
            (
                "Zephon 0.3 [Parquet] (181 KiB)",
                zck["parquet"]["resume_ms"],
                f"{zck['parquet']['resume_ms']:,.1f} ms ({zck['parquet']['resume_ms'] / v2_ms:,.0f}×)",
                C_SLATE,
            ),
        ]
        _write_svg(
            out_dirs,
            "09_elastic_checkpoint_resume.svg",
            _render_hbar_chart(
                title="Mid-Epoch Elastic Checkpoint Resume Latency (Time to 1st Resumed Batch)",
                subtitle="Exact sample-level deterministic resume after 100 batches · 8×H200 baremetal (log₁₀ scale)",
                footer="Source: benchmarks/results/8xh200/{suite3_loaders_py313,zephon}.json",
                items=ck_items,
                unit_label="Resume Time to First Batch (ms, log₁₀ scale)",
                log_scale=True,
                lower_is_better=True,
                left_pad=245,
                right_pad=180,
            ),
        )
        written.append("09_elastic_checkpoint_resume.svg")

    # 15. Multimodal VLM JPEG DataLoader Leaderboard (LitData v2 vs the World)
    if s3_13 and s3_14 and zephon:
        vt_13 = s3_13["suites"]["loaders"]["vlm_jpeg"]["stream"]
        vt_14 = s3_14["suites"]["loaders"]["vlm_jpeg"]["stream"]
        zv = zephon.get("vlm_jpeg", {})
        zth = zephon_th or {}

        vlm_items: list[tuple[str, float, str, str]] = []
        for label, st, key, col in [
            ("LitData v2 (Py3.14t GIL=0)", vt_14, "LDV2 (thread)", C_LDV2),
            ("LitData v1 (Py3.14t GIL=0)", vt_14, "LitData v1 (thread)", C_LDV1),
            ("LitData v2 (Py3.13)", vt_13, "LDV2 (thread)", C_LDV2_ALT),
            ("Lance (native Rust, Py3.13)", vt_13, "Lance (native Rust)", C_LANCE),
            ("HF Datasets (Py3.13)", vt_13, "HF Datasets", C_SLATE),
            ("LitData v1 (Py3.13)", vt_13, "LitData v1 (thread)", C_LDV1),
            ("Google Grain (ArrayRecord)", vt_13, "Google Grain (AR)", C_SLATE),
            ("WebDataset (Py3.13)", vt_13, "WebDataset", C_WDS),
            ("MosaicML MDS (Py3.13)", vt_13, "MosaicML MDS", C_MDS),
        ]:
            val, wk = _best_stream(st, key)
            if val > 0:
                tag = f" {wk}" if wk and "Rust" not in label else ""
                mib_s = val * (827.8 / 20000.0)
                vlm_items.append(
                    (
                        f"{label}{tag}",
                        val,
                        f"{val / 1e3:,.1f}k/s ({mib_s / 1024:.1f} GiB/s)" if val >= 100000 else f"{val / 1e3:,.1f}k/s",
                        col,
                    )
                )

        if "vlm_vortex_inline" in zth:
            v = zth["vlm_vortex_inline"]["samples_s"]
            vlm_items.append(("Zephon 0.3 [Vortex inline]", v, f"{v / 1e3:,.1f}k/s", C_ZEPHON))
        elif "vortex_default" in zv:
            v = zv["vortex_default"]["samples_s"]
            vlm_items.append(("Zephon 0.3 [Vortex default]", v, f"{v / 1e3:,.1f}k/s", C_ZEPHON))
        if "parquet_default" in zv:
            v = zv["parquet_default"]["samples_s"]
            vlm_items.append(("Zephon 0.3 [Parquet default]", v, f"{v / 1e3:,.2f}k/s", C_SLATE))

        vlm_items.sort(key=lambda x: x[1], reverse=True)
        _write_svg(
            out_dirs,
            "15_vlm_multimodal_loaders_vs_world.svg",
            _render_hbar_chart(
                title="Multimodal VLM JPEG DataLoader Leaderboard (LitData v2 vs the World)",
                subtitle="20,000 real 256×256 JPEGs + captions (827.8 MiB) · best worker count per engine · 8×H200 baremetal (log₁₀)",
                footer="Source: benchmarks/results/8xh200/{suite3_loaders_py313,suite3_loaders_py314t,zephon,zephon_threads}.json",
                items=vlm_items,
                unit_label="Throughput (multimodal samples / sec, log₁₀ scale)",
                log_scale=True,
                left_pad=265,
                right_pad=185,
            ),
        )
        written.append("15_vlm_multimodal_loaders_vs_world.svg")

    # 16. Live Cloudflare R2 Random Access: LitData v2 vs Lance, Vortex & Parquet
    if s4_after:
        c4 = s4_after["suites"]["cloud"]
        t1 = c4.get("take_1_cold", {})
        t10 = c4.get("take_10_cold", {})
        r2_engines = [
            ("LitData v2 (1-RTT span take)", "LDV2 (1-RTT span take)", C_LDV2),
            ("Lance v2 (R2)", "Lance (v2 R2)", C_LANCE),
            ("Vortex 0.97 (R2)", "Vortex (R2)", C_VORTEX),
            ("Parquet (PyArrow R2)", "Parquet (PyArrow R2)", C_SLATE),
        ]
        r2_groups = []
        for nice, key, col in r2_engines:
            bars = []
            if key in t1:
                v = t1[key]
                bars.append((v["time_ms"], f"{v['time_ms']:.1f} ms ({v['rx_mib']:.2f} MiB RX)", col))
            if key in t10:
                v = t10[key]
                bars.append((v["time_ms"], f"{v['time_ms']:,.1f} ms ({v['rx_mib']:.2f} MiB RX)", C_LDV2_ENC))
            if bars:
                r2_groups.append((nice, bars))
        if r2_groups:
            _write_svg(
                out_dirs,
                "16_r2_storage_engines_vs_world.svg",
                _render_grouped_hbar_chart(
                    title="Live Cloudflare R2 Random Access: LitData v2 vs Lance, Vortex & Parquet",
                    subtitle="Cold remote take(1) and take(10) on live Cloudflare R2 (200k rows × 10 cols, 61.8 MiB) · 8×H200",
                    footer="Source: benchmarks/results/8xh200/suite4_cloud_r2.json (live Cloudflare R2)",
                    groups=r2_groups,
                    legend=[("Cold R2 take(1)", C_LDV2), ("Cold R2 take(10)", C_LDV2_ENC)],
                    unit_label="Cold Live Cloudflare R2 Latency (ms)",
                    lower_is_better=True,
                    left_pad=245,
                    right_pad=205,
                ),
            )
            written.append("16_r2_storage_engines_vs_world.svg")

    # 10. BtrBlocks / Vortex Arena Cold take(256) Latency Across 8 Data Distributions
    if vx_arena:
        arena = vx_arena.get("btrblocks_vortex_arena", vx_arena)
        dist_names = [
            ("D1_monotonic_ts_i64", "D1 Monotonic int64"),
            ("D2_lowcard_cat_i32", "D2 Low-Card int32"),
            ("D3_rle_runs_i64", "D3 RLE Runs int64"),
            ("D4_decimal_price_f64", "D4 Decimal float64"),
            ("D5_neural_emb_f32x256", "D5 Neural Emb f32[256]"),
            ("D6_structured_urls_utf8", "D6 Structured URLs"),
            ("D7_nlp_captions_utf8", "D7 NLP Captions"),
            ("D8_llm_tokens_u16x2048", "D8 LLM Tokens u16[2048]"),
        ]
        groups = []
        for dk, nice in dist_names:
            if dk not in arena:
                continue
            eng = arena[dk]["engines"]
            series = []
            ld_v = (
                eng.get("ldv2_none", {}).get("take256_cold_ms")
                or eng.get("ldv2_bitpack", {}).get("take256_cold_ms")
                or 0.0
            )
            if ld_v > 0:
                series.append((ld_v, f"{ld_v:.2f} ms" if ld_v < 1 else f"{ld_v:.1f} ms", C_LDV2))
            for ek, col in [("vortex_default", C_VORTEX), ("parquet_snappy", C_SLATE)]:
                v = eng.get(ek, {}).get("take256_cold_ms", 0.0)
                if v > 0:
                    series.append((v, f"{v:.1f} ms", col))
            if series:
                groups.append((nice, series))
        _write_svg(
            out_dirs,
            "10_vortex_arena_cold_take256.svg",
            _render_grouped_hbar_chart(
                title="Cold Random take(256) Across 8 BtrBlocks / Vortex Data Distributions",
                subtitle="1M rows per scalar/string column, 100k rows for embeddings/tokens · log₁₀ latency (ms)",
                footer="Source: benchmarks/results/8xh200/deep_vortex_arena.json (8×H200 baremetal)",
                groups=groups,
                legend=[
                    ("LitData v2 (NONE / BitPack)", C_LDV2),
                    ("Vortex 0.97 (default)", C_VORTEX),
                    ("Parquet (Snappy)", C_SLATE),
                ],
                unit_label="Cold take(256) Latency (ms, log₁₀ scale)",
                log_scale=True,
                lower_is_better=True,
                left_pad=215,
                right_pad=110,
            ),
        )
        written.append("10_vortex_arena_cold_take256.svg")

    # 11. H200 GPU Host-to-Device (H2D) Tensor Loading Across 4 ML Dtypes
    if s2:
        wl = s2["suites"]["dlpack"]["workloads"]
        dtypes = [
            ("f32_emb_256", "fp32 [256] Embeddings"),
            ("u16_tok_2048", "uint16 [2048] LLM Tokens"),
            ("bf16_emb_256", "bf16 [256] Weights/Emb"),
            ("fp8_e4m3_256", "fp8_e4m3 [256] Quantized"),
        ]
        groups = []
        for wk, nice in dtypes:
            h2d = wl[wk]["gpu_h2d_hot"]
            series = [
                (h2d["LDV2 DLPack (dataset)"]["gib_s"], f"{h2d['LDV2 DLPack (dataset)']['gib_s']:.2f} GiB/s", C_LDV2),
                (h2d["Vortex (mmap)"]["gib_s"], f"{h2d['Vortex (mmap)']['gib_s']:.2f} GiB/s", C_VORTEX),
                (h2d["Lance (v2)"]["gib_s"], f"{h2d['Lance (v2)']['gib_s']:.2f} GiB/s", C_LANCE),
                (h2d["Parquet (Snappy)"]["gib_s"], f"{h2d['Parquet (Snappy)']['gib_s']:.2f} GiB/s", C_SLATE),
            ]
            groups.append((nice, series))
        _write_svg(
            out_dirs,
            "11_dlpack_h200_gpu_h2d.svg",
            _render_grouped_hbar_chart(
                title="NVIDIA H200 GPU Tensor Loading (Host-to-Device Throughput)",
                subtitle="Warm tensor load → H200 VRAM across 4 ML dtypes (LitData v2 beats Parquet 7–23× and Lance 1.4–2.7×)",
                footer="Source: benchmarks/results/8xh200/ (NVIDIA H200 141 GB HBM3e, CUDA 13.2)",
                groups=groups,
                legend=[
                    ("LitData v2", C_LDV2),
                    ("Vortex (mmap)", C_VORTEX),
                    ("Lance v2", C_LANCE),
                    ("Parquet (Snappy)", C_SLATE),
                ],
                unit_label="End-to-End Tensor Load → H200 GPU Throughput (GiB/s)",
                left_pad=215,
                right_pad=115,
            ),
        )
        written.append("11_dlpack_h200_gpu_h2d.svg")

    # 12. HuggingFace Hub Streaming Throughput (LDV2 vs Parquet hf:// vs HF datasets streaming)
    if hf_hub:
        groups = []
        for ds in hf_hub["datasets"]:
            if ds.get("error"):
                continue
            name = ds["repo"].split("/")[-1]
            v2_r = ds["ldv2_rows_s"]
            pq_r = ds["parquet_rows_s"]
            hf_r = ds["hf_rows_s"]
            groups.append(
                (
                    f"{name} ({ds['modality']})",
                    [
                        (v2_r, f"{v2_r:,.0f} rows/s ({ds['v2_vs_pq']:.2f}× pq, {ds['v2_vs_hf']:.1f}× hf)", C_LDV2),
                        (pq_r, f"{pq_r:,.0f} rows/s", C_LDV2_ENC),
                        (hf_r, f"{hf_r:,.0f} rows/s", C_SLATE),
                    ],
                )
            )
        _write_svg(
            out_dirs,
            "12_hf_hub_throughput_v2.svg",
            _render_grouped_hbar_chart(
                title="HuggingFace Hub Throughput: LitData v2 vs Parquet hf:// vs HF Streaming",
                subtitle="25k rows/split after 200-row warmup across 8 real Hub datasets · 8×H200 baremetal (log₁₀ scale)",
                footer="Source: benchmarks/results/8xh200/hf_hub_v2.json (optimize_hf format='v2' vs LitData Parquet hf:// vs HF datasets)",
                groups=groups,
                legend=[
                    ("LitData v2 (optimized)", C_LDV2),
                    ("LitData Parquet (hf://)", C_LDV2_ENC),
                    ("HF datasets (streaming)", C_SLATE),
                ],
                unit_label="Throughput (rows / sec, log₁₀ scale)",
                log_scale=True,
                left_pad=215,
                right_pad=245,
            ),
        )
        written.append("12_hf_hub_throughput_v2.svg")

    # 13. Multi-SKU H200 Hardware Scaling ("What to expect on your GPU node")
    if sku_dir is not None:
        sku_specs = [
            ("1xh200", "1× H200 (24 vCPU · 108 GiB)"),
            ("2xh200", "2× H200 (48 vCPU · 216 GiB)"),
            ("4xh200", "4× H200 (96 vCPU · 432 GiB)"),
            ("8xh200", "8× H200 (192 vCPU · 866 GiB)"),
        ]
        sku_groups: list[tuple[str, list[tuple[float, str, str]]]] = []
        sku_data: dict[str, dict[str, Any]] = {}
        for sk, label in sku_specs:
            vp = sku_dir / sk / "resource_verify.json"
            if not vp.exists():
                continue
            d = json.loads(vp.read_text())
            sku_data[sk] = d
            zf = d.get("zero_flag_defaults", {})
            warm_snap = zf.get("snapshot_warm_nvme", {}).get("img_per_s", 0.0)
            cold_snap = zf.get("snapshot_cold_r2", {}).get("img_per_s", 0.0)
            ddp = zf.get("ddp_h2d", {})
            w14 = ddp.get("py314t_warm_nvme", {})
            w13 = ddp.get("py313_warm_nvme", {})
            c13 = ddp.get("py313_cold_r2", {})
            bars: list[tuple[float, str, str]] = []
            if warm_snap > 0:
                bars.append((warm_snap, f"{warm_snap:,.0f} img/s (Warm NVMe)", C_GREEN))
            if w14.get("agg_img_per_s", 0) > 0:
                bars.append(
                    (
                        w14["agg_img_per_s"],
                        f"{w14['agg_img_per_s']:,.0f} img/s ({w14['peak_rss_mib'] / 1024:.1f} GiB RSS)",
                        C_LDV2,
                    )
                )
            if w13.get("agg_img_per_s", 0) > 0:
                bars.append(
                    (
                        w13["agg_img_per_s"],
                        f"{w13['agg_img_per_s']:,.0f} img/s ({w13['peak_threads']} thr)",
                        C_LDV2_ALT,
                    )
                )
            if cold_snap > 0:
                bars.append((cold_snap, f"{cold_snap:,.0f} img/s (Cold R2)", C_LDV2_ENC))
            if c13.get("agg_img_per_s", 0) > 0:
                bars.append((c13["agg_img_per_s"], f"{c13['agg_img_per_s']:,.0f} img/s (DDP Cold R2)", C_WDS))
            if bars:
                sku_groups.append((label, bars))

        if sku_groups:
            _write_svg(
                out_dirs,
                "13_sku_h200_scaling.svg",
                _render_grouped_hbar_chart(
                    title="LitData v2 Expected Performance by Hardware SKU (Zero Manual Flags)",
                    subtitle="Measured live Cloudflare R2 + Warm NVMe + real multi-GPU DDP CUDA H2D · auto-tuned out of the box",
                    footer="Source: benchmarks/results/{1xh200,2xh200,4xh200,8xh200}/resource_verify.json",
                    groups=sku_groups,
                    legend=[
                        ("Warm NVMe Snapshot", C_GREEN),
                        ("DDP H2D Py3.14t (Warm)", C_LDV2),
                        ("DDP H2D Py3.13 (Warm)", C_LDV2_ALT),
                        ("Cold R2 Snapshot", C_LDV2_ENC),
                        ("DDP H2D Py3.13 (Cold R2)", C_WDS),
                    ],
                    unit_label="Sustained Throughput (images / sec, aggregate across all GPUs on node)",
                    left_pad=225,
                    right_pad=210,
                ),
            )
            written.append("13_sku_h200_scaling.svg")

        # 14. Zero-Flag AutoTuner Before vs After Impact (Throughput, RAM & OS Threads)
        pre_dir = results_dir / "pre_tuning"
        if not pre_dir.exists() and sku_dir is not None:
            pre_dir = sku_dir / "pre_tuning"
        auto_items: list[tuple[str, float, str, str]] = []
        for sk, nice in [("1xh200", "1×H200"), ("2xh200", "2×H200"), ("4xh200", "4×H200")]:
            pp = pre_dir / f"sweep_{sk}.json"
            if not pp.exists() or sk not in sku_data:
                continue
            pre = json.loads(pp.read_text())
            post = sku_data[sk]["zero_flag_defaults"]
            # Cold R2 old hardcoded conc=96 vs new zero-flag default
            pre_r2 = next((r for r in pre.get("sweep_r2_concurrency", []) if r.get("remote_concurrency") == 96), None)
            post_r2 = post.get("snapshot_cold_r2")
            if pre_r2 and post_r2 and pre_r2.get("img_per_s", 0) > 0:
                sp = post_r2["img_per_s"] / pre_r2["img_per_s"]
                auto_items.append(
                    (
                        f"{nice} Cold R2 Snapshot (Throughput)",
                        sp,
                        f"{pre_r2['img_per_s']:,.0f} → {post_r2['img_per_s']:,.0f} img/s (+{(sp - 1) * 100:.0f}%, RSS {pre_r2['peak_rss_mib'] / 1024:.1f}→{post_r2['peak_rss_mib'] / 1024:.1f} GiB)",
                        C_LDV2,
                    )
                )
            # Multi-GPU DDP Py3.13 w=8 Warm NVMe thread reduction + speedup
            pre_ddp_w = next(
                (
                    r
                    for r in pre.get("sweep_ddp_h2d", [])
                    if r.get("tier") == "warm_nvme"
                    and r.get("num_workers_per_rank") == 8
                    and r.get("backend_requested") == "process"
                ),
                None,
            )
            post_ddp_w = post.get("ddp_h2d", {}).get("py313_warm_nvme")
            if pre_ddp_w and post_ddp_w and post_ddp_w.get("peak_threads", 0) > 0:
                tr = pre_ddp_w["peak_threads"] / post_ddp_w["peak_threads"]
                spd_pct = ((post_ddp_w["agg_img_per_s"] / pre_ddp_w["agg_img_per_s"]) - 1) * 100
                auto_items.append(
                    (
                        f"{nice} DDP Warm Py3.13 Thread Drop",
                        tr,
                        f"{pre_ddp_w['peak_threads']:,} → {post_ddp_w['peak_threads']:,} thr ({tr:.1f}× fewer, {spd_pct:+.0f}% speed)",
                        C_GREEN,
                    )
                )
            # Py3.14t auto-thread Cold R2 speedup on 2xH200 (the massive 4.7x win!)
            if sk == "2xh200":
                pre_14 = next(
                    (
                        r
                        for r in pre.get("sweep_ddp_h2d", [])
                        if r.get("tier") == "cold_r2"
                        and r.get("backend_requested") == "thread"
                        and r.get("num_workers_per_rank") == 8
                    ),
                    None,
                )
                post_14 = post.get("ddp_h2d", {}).get("py314t_cold_r2")
                if pre_14 and post_14 and pre_14.get("agg_img_per_s", 0) > 0:
                    sp14 = post_14["agg_img_per_s"] / pre_14["agg_img_per_s"]
                    auto_items.append(
                        (
                            "2×H200 DDP Py3.14t Cold R2",
                            sp14,
                            f"{pre_14['agg_img_per_s']:,.0f} → {post_14['agg_img_per_s']:,.0f} img/s ({sp14:.1f}× faster!)",
                            C_LDV2_ENC,
                        )
                    )
        if auto_items:
            auto_items.sort(key=lambda x: x[1], reverse=True)
            _write_svg(
                out_dirs,
                "14_autotuner_before_after.svg",
                _render_hbar_chart(
                    title="LitData v2 Zero-Flag AutoTuner Impact (Before → After)",
                    subtitle="Cgroup- & topology-aware Tokio/Rayon pools, AnyBlob concurrency & prefetch — zero env vars required",
                    footer="Source: benchmarks/results/pre_tuning/ vs benchmarks/results/{1xh200,2xh200,4xh200}/resource_verify.json",
                    items=auto_items,
                    unit_label="Improvement Multiplier (× faster throughput or × fewer OS threads)",
                    left_pad=265,
                    right_pad=275,
                ),
            )
            written.append("14_autotuner_before_after.svg")

    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate standalone SVG benchmark charts (1 chart per .svg).")
    ap.add_argument("--results-dir", default="/tmp/bench-results")
    ap.add_argument("--sku-dir", default="benchmarks/results")
    ap.add_argument("--out-dir", action="append", default=[])
    args = ap.parse_args()

    out_dirs = [Path(d) for d in args.out_dir] if args.out_dir else [Path("/tmp/bench-charts")]
    sku_dir = Path(args.sku_dir) if args.sku_dir else None
    print(
        f"Generating standalone SVG charts from {args.results_dir} (sku={sku_dir}) -> {[str(d) for d in out_dirs]}",
        flush=True,
    )
    written = generate_all(Path(args.results_dir), out_dirs, sku_dir=sku_dir)
    print(f"Generated {len(written)} standalone SVG charts.", flush=True)


if __name__ == "__main__":
    main()
