#!/usr/bin/env python3
"""Deterministic Standalone SVG Chart Generator (1 chart per .svg).

Reads verified benchmark JSON artifacts under `benchmarks/results/` and generates
12 clean, standalone dark-canvas SVGs (Lightning AI house palette, literal hex
attributes only, zero `currentColor`) into one or more `--out-dir` paths.

Usage:
    python benchmarks/charts/generate_svgs.py \
        --results-dir benchmarks/results/8xh200 \
        --sku-dir benchmarks/results \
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
C_LDV2_ALT = "#a78bfa"  # Soft Violet (secondary LitData v2)
C_LDV2_ENC = "#38bdf8"  # Sky (AES-256-GCM / Cold R2)
C_LDV1 = "#6366f1"  # Indigo (LitData v1)
C_GREEN = "#22c55e"  # Green (Warm NVMe highlight)
C_VORTEX = "#f97316"  # Orange (Vortex)
C_LANCE = "#06b6d4"  # Cyan (Lance)
C_ZEPHON = "#ec4899"  # Pink (Zephon)
C_MDS = "#14b8a6"  # Teal (MosaicML MDS)
C_WDS = "#f59e0b"  # Amber (WebDataset)
C_ARROW = "#eab308"  # Yellow (Arrow / Polars / Safetensors)
C_SLATE = "#64748b"  # Slate (Parquet / DuckDB / HF / Grain)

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
        f'  <text x="32" y="42" fill="{TEXT}" font-family="{FONT}" font-size="20" font-weight="700">{escape(title)}</text>',
        f'  <text x="32" y="65" fill="{SUBTEXT}" font-family="{FONT}" font-size="13">{escape(subtitle)}</text>',
        f'  <line x1="32" y1="80" x2="{w - 32}" y2="80" stroke="{BORDER}" stroke-width="1"/>',
        f'  <text x="32" y="{h - 18}" fill="{MUTED}" font-family="{FONT}" font-size="11">{escape(footer)}</text>',
    ]


def _render_hbar_chart(
    *,
    title: str,
    subtitle: str,
    footer: str,
    items: list[tuple[str, float, str, str]],
    unit_label: str,
    log_scale: bool = False,
    lower_is_better: bool = False,
    left_pad: int = 245,
    right_pad: int = 145,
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

    badge = "Lower is better" if lower_is_better else "Higher is better"
    svg.append(
        f'  <rect x="{w - 156}" y="22" width="124" height="24" rx="12" fill="{PANEL}" stroke="{BORDER}" stroke-width="1"/>'
    )
    svg.append(
        f'  <text x="{w - 94}" y="38" text-anchor="middle" fill="{SUBTEXT}" font-family="{FONT}" font-size="11" font-weight="600">{badge}</text>'
    )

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
        lbl = f"{tk:,.0f}" if tk >= 10 else f"{tk:g}"
        svg.append(
            f'  <text x="{gx:.1f}" y="{top_y + len(items) * row_h + 20}" text-anchor="middle" '
            f'fill="{MUTED}" font-family="{MONO}" font-size="10.5">{lbl}</text>'
        )

    svg.append(
        f'  <text x="{plot_x + plot_w / 2:.1f}" y="{top_y + len(items) * row_h + 38}" text-anchor="middle" '
        f'fill="{SUBTEXT}" font-family="{FONT}" font-size="11.5">{escape(unit_label)}</text>'
    )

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
    groups: list[tuple[str, list[tuple[float, str, str]]]],
    legend: list[tuple[str, str]],
    unit_label: str,
    log_scale: bool = False,
    lower_is_better: bool = False,
    left_pad: int = 235,
    right_pad: int = 155,
) -> str:
    w = 980
    n_series = max((len(s) for _, s in groups), default=1)
    bar_h = 15 if n_series <= 2 else (12 if n_series <= 4 else 10)
    bar_gap = 4 if n_series <= 4 else 3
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

    lx = 32.0
    for leg_label, leg_col in legend:
        svg.append(f'  <rect x="{lx:.1f}" y="90" width="12" height="12" rx="3" fill="{leg_col}"/>')
        svg.append(
            f'  <text x="{lx + 18:.1f}" y="100" fill="{SUBTEXT}" font-family="{FONT}" font-size="12" font-weight="500">{escape(leg_label)}</text>'
        )
        lx += 28 + len(leg_label) * 7.2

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
            is_primary = s_idx == 0 and (is_ld or col == C_LDV2)
            svg.append(
                f'  <text x="{plot_x + bw + 7:.1f}" y="{by + bar_h - 1.5:.1f}" '
                f'fill="{TEXT if is_primary else SUBTEXT}" font-family="{MONO}" font-size="10.5" font-weight="{"700" if is_primary else "500"}">{escape(val_txt)}</text>'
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

    def _load(name: str) -> dict[str, Any] | None:
        p = results_dir / name
        if p.exists():
            return json.loads(p.read_text())
        if sku_dir is not None:
            p2 = sku_dir / "8xh200" / name
            if p2.exists():
                return json.loads(p2.read_text())
        return None

    def _load_sku(sku: str, name: str) -> dict[str, Any] | None:
        if sku_dir is not None:
            p = sku_dir / sku / name
            if p.exists():
                return json.loads(p.read_text())
        return None

    s1 = _load("suite1_storage_nvme.json")
    s3_13 = _load("suite3_loaders_py313.json")
    s3_14 = _load("suite3_loaders_py314t.json")
    s4 = _load("suite4_cloud_r2.json")
    vx_arena = _load("deep_vortex_arena.json")
    zephon = _load("zephon.json")
    zephon_th = _load("zephon_threads.json")
    hf_hub = _load("hf_hub_v2.json")
    r2_img = _load("r2_imagenet1m_full.json")
    s2_4x = _load_sku("4xh200", "litdata_vs_world.json") or _load_sku("2xh200", "litdata_vs_world.json")

    def _best_stream(stream_dict: dict[str, Any], key: str) -> tuple[float, str]:
        best_s, best_w = 0.0, ""
        for wk in ("w0", "w4", "w8"):
            v = stream_dict.get(wk, {}).get(key, {})
            if isinstance(v, dict) and v.get("samples_s", 0.0) > best_s:
                best_s = float(v["samples_s"])
                best_w = wk.replace("w", "w=")
        return best_s, best_w

    # 01. LLM Token Pretraining DataLoaders
    if s3_13 and s3_14 and zephon:
        st_13 = s3_13["suites"]["loaders"]["llm_tokens"]["stream"]
        st_14 = s3_14["suites"]["loaders"]["llm_tokens"]["stream"]
        zl = zephon["llm_tokens"]
        zth = zephon_th or {}

        llm_items: list[tuple[str, float, str, str]] = []
        for label, st, key, col in [
            ("LitData v2 (Py3.14t GIL=0)", st_14, "LDV2 (thread)", C_LDV2),
            ("LitData v1 (Py3.14t GIL=0)", st_14, "LitData v1 (thread)", C_LDV1),
            ("LitData v2 (Py3.13)", st_13, "LDV2 (thread)", C_LDV2_ALT),
            ("LitData v1 (Py3.13)", st_13, "LitData v1 (thread)", C_LDV1),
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
                "Zephon 0.3 [Lance]",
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
                    "Zephon 0.3 [Vortex]",
                    zl["vortex_default"]["samples_s"],
                    f"{zl['vortex_default']['samples_s'] / 1e3:,.1f}k/s",
                    C_ZEPHON,
                ),
                (
                    "Zephon 0.3 [Parquet]",
                    zl["parquet_default"]["samples_s"],
                    f"{zl['parquet_default']['samples_s'] / 1e3:,.2f}k/s",
                    C_SLATE,
                ),
            ]
        )
        llm_items.sort(key=lambda x: x[1], reverse=True)
        _write_svg(
            out_dirs,
            "01_llm_dataloaders.svg",
            _render_hbar_chart(
                title="LLM Token Pretraining DataLoaders",
                subtitle="100,000 × uint16[2048] sequences (390.6 MiB raw) · best worker count per engine · 8×H200 (log₁₀)",
                footer="Source: benchmarks/results/8xh200/{suite3_loaders_py313,suite3_loaders_py314t,zephon,zephon_threads}.json",
                items=llm_items,
                unit_label="Throughput (samples / sec, log₁₀ scale)",
                log_scale=True,
                left_pad=265,
                right_pad=120,
            ),
        )
        written.append("01_llm_dataloaders.svg")

    # 02. Multimodal VLM JPEG DataLoaders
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
            vlm_items.append(("Zephon 0.3 [Vortex]", v, f"{v / 1e3:,.1f}k/s", C_ZEPHON))
        if "parquet_default" in zv:
            v = zv["parquet_default"]["samples_s"]
            vlm_items.append(("Zephon 0.3 [Parquet]", v, f"{v / 1e3:,.2f}k/s", C_SLATE))

        vlm_items.sort(key=lambda x: x[1], reverse=True)
        _write_svg(
            out_dirs,
            "02_vlm_dataloaders.svg",
            _render_hbar_chart(
                title="Multimodal VLM JPEG DataLoaders",
                subtitle="20,000 real 256×256 JPEGs + captions (827.8 MiB) · best worker count per engine · 8×H200 (log₁₀)",
                footer="Source: benchmarks/results/8xh200/{suite3_loaders_py313,suite3_loaders_py314t,zephon,zephon_threads}.json",
                items=vlm_items,
                unit_label="Throughput (multimodal samples / sec, log₁₀ scale)",
                log_scale=True,
                left_pad=265,
                right_pad=190,
            ),
        )
        written.append("02_vlm_dataloaders.svg")

    # 03. Mid-Epoch Elastic Checkpoint Resume Latency
    if s3_13 and zephon:
        ck = s3_13["suites"]["loaders"]["llm_tokens"]["checkpoint"]
        zck = zephon["checkpointing"]
        v2_ms = float(ck["LDV2"]["resume_first_batch_ms"])
        v2_sz = int(ck["LDV2"]["size_bytes"])
        v1_sz = int(ck["LitData v1"]["size_bytes"])
        mds_sz = int(ck["MosaicML MDS"]["size_bytes"])
        gr_sz = int(ck["Google Grain"]["size_bytes"])
        ck_items = [
            (f"LitData v2 ({v2_sz:,} B)", v2_ms, f"{v2_ms:.2f} ms (#1 fastest)", C_LDV2),
            (
                f"LitData v1 ({v1_sz:,} B)",
                ck["LitData v1"]["resume_first_batch_ms"],
                f"{ck['LitData v1']['resume_first_batch_ms']:.2f} ms ({ck['LitData v1']['resume_first_batch_ms'] / v2_ms:.1f}×)",
                C_LDV1,
            ),
            (
                f"MosaicML MDS ({mds_sz:,} B)",
                ck["MosaicML MDS"]["resume_first_batch_ms"],
                f"{ck['MosaicML MDS']['resume_first_batch_ms']:.1f} ms ({ck['MosaicML MDS']['resume_first_batch_ms'] / v2_ms:.0f}×)",
                C_MDS,
            ),
            (
                f"Google Grain ({gr_sz:,} B)",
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
            "03_elastic_checkpoint_resume.svg",
            _render_hbar_chart(
                title="Elastic Checkpoint Resume Latency",
                subtitle="Exact mid-epoch sample-level resume to 1st batch after 100 batches · 8×H200 (log₁₀ scale)",
                footer="Source: benchmarks/results/8xh200/{suite3_loaders_py313,zephon}.json",
                items=ck_items,
                unit_label="Resume Time to First Batch (ms, log₁₀ scale)",
                log_scale=True,
                lower_is_better=True,
                left_pad=265,
                right_pad=185,
            ),
        )
        written.append("03_elastic_checkpoint_resume.svg")

    # 04 & 05. Full ImageNet-1K (1,281,167 real JPEGs = 136.83 GiB) on Live Cloudflare R2
    if r2_img:
        skip_codec_variants = {"ZSTD", "LZ4"}

        def _build_r2_groups(rows: list[dict[str, Any]]) -> list[tuple[str, list[tuple[float, str, str]]]]:
            by_lib: dict[str, dict[str, dict[str, Any]]] = {}
            for r in rows:
                if r.get("error") or r.get("img_s", 0) <= 0:
                    continue
                if any(tok in r["library"] for tok in skip_codec_variants):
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
                    title="ImageNet-1K Cloud Streaming (Live Cloudflare R2)",
                    subtitle=f"{r2_img.get('total_images', 1281167):,} real JPEGs ({r2_img.get('total_raw_mib', 140118) / 1024:.2f} GiB, 2,320 shards) · Cold R2 Epoch 1 vs Warm NVMe Epoch 2 (log₁₀)",
                    footer="Source: benchmarks/results/8xh200/r2_imagenet1m_full.json (8×H200, live Cloudflare R2)",
                    groups=raw_groups,
                    legend=[("Cold Cloudflare R2 (Epoch 1)", C_LDV2), ("Warm NVMe Cache (Epoch 2)", C_GREEN)],
                    unit_label="Raw JPEG Streaming Throughput (images / sec, log₁₀ scale)",
                    log_scale=True,
                    left_pad=280,
                    right_pad=235,
                ),
            )
            written.append("04_r2_imagenet1m_raw_streaming.svg")

        dec_groups = _build_r2_groups(r2_img.get("decoded_224", []))
        if dec_groups:
            dec_groups = [
                (
                    lbl.replace("StreamingDL FusedJPEG", "FusedJPEG").replace("Snapshot FusedJPEG", "Snapshot Fused"),
                    bars,
                )
                for lbl, bars in dec_groups
            ]
            _write_svg(
                out_dirs,
                "05_r2_imagenet1m_decoded224.svg",
                _render_grouped_hbar_chart(
                    title="ImageNet-1K Decoded 224×224 RGB Training (Live R2)",
                    subtitle=f"{r2_img.get('total_images', 1281167):,} real JPEGs ({r2_img.get('total_raw_mib', 140118) / 1024:.2f} GiB) · FusedJPEGDecoder vs PIL",
                    footer="Source: benchmarks/results/8xh200/r2_imagenet1m_full.json (8×H200, live Cloudflare R2)",
                    groups=dec_groups,
                    legend=[("Cold Cloudflare R2 (Epoch 1)", C_LDV2), ("Warm NVMe Cache (Epoch 2)", C_GREEN)],
                    unit_label="Decoded 224×224 Training Throughput (images / sec)",
                    left_pad=295,
                    right_pad=205,
                ),
            )
            written.append("05_r2_imagenet1m_decoded224.svg")

    # 06. Cold Real NVMe Full-Table Scan Leaderboard
    if s1:
        cold = s1["suites"]["storage"]["full_scan_cold"]
        rows = sorted(
            [
                (_display_name(k), v["mib_s"], f"{v['mib_s']:,.1f} MiB/s", _color_for(k))
                for k, v in cold.items()
                if v.get("mib_s", 0) > 0
            ],
            key=lambda x: x[1],
            reverse=True,
        )
        _write_svg(
            out_dirs,
            "06_nvme_cold_scan.svg",
            _render_hbar_chart(
                title="Cold Real NVMe Full-Table Scan Leaderboard",
                subtitle="ext4 NVMe with posix_fadvise(DONTNEED) eviction · 500k rows × 10 cols (154.5 MiB) · 8×H200",
                footer="Source: benchmarks/results/8xh200/suite1_storage_nvme.json (8×H200 baremetal)",
                items=rows,
                unit_label="Cold NVMe Scan Throughput (MiB/s)",
                left_pad=235,
                right_pad=135,
            ),
        )
        written.append("06_nvme_cold_scan.svg")

    # 07. Live Cloudflare R2 Random Access (take(1) & take(10))
    if s4:
        c4 = s4["suites"]["cloud"]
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
                "07_r2_random_access.svg",
                _render_grouped_hbar_chart(
                    title="Live Cloudflare R2 Random Access Latency",
                    subtitle="Cold remote take(1) and take(10) on live Cloudflare R2 (200k rows × 10 cols, 61.8 MiB) · 8×H200",
                    footer="Source: benchmarks/results/8xh200/suite4_cloud_r2.json (live Cloudflare R2)",
                    groups=r2_groups,
                    legend=[("Cold R2 take(1)", C_LDV2), ("Cold R2 take(10)", C_LDV2_ENC)],
                    unit_label="Cold Live Cloudflare R2 Latency (ms)",
                    lower_is_better=True,
                    left_pad=245,
                    right_pad=215,
                ),
            )
            written.append("07_r2_random_access.svg")

    # 08. NVIDIA H200 GPU Tensor Loading (Host-to-Device Throughput Across 4 ML Dtypes)
    if s2_4x:
        wl = s2_4x["suites"]["dlpack"]["workloads"]
        dtypes = [
            ("f32_emb_256", "fp32 [256] Embeddings"),
            ("u16_tok_2048", "uint16 [2048] LLM Tokens"),
            ("bf16_emb_256", "bf16 [256] Weights/Emb"),
            ("fp8_e4m3_256", "fp8_e4m3 [256] Quantized"),
        ]
        groups = []
        for wk, nice in dtypes:
            h2d = wl[wk]["gpu_h2d_hot"]
            ld_val = h2d.get("LDV2 NumPy/PEP3118", {}).get("gib_s", 0.0)
            st_val = h2d.get("Safetensors (sharded)", {}).get("gib_s", 0.0)
            vx_val = h2d.get("Vortex (mmap)", {}).get("gib_s", 0.0)
            ln_val = h2d.get("Lance (v2)", {}).get("gib_s", 0.0)
            pq_val = h2d.get("Parquet (Snappy)", {}).get("gib_s", 0.0)
            groups.append(
                (
                    nice,
                    [
                        (ld_val, f"{ld_val:.2f} GiB/s", C_LDV2),
                        (st_val, f"{st_val:.2f} GiB/s", C_ARROW),
                        (vx_val, f"{vx_val:.2f} GiB/s", C_VORTEX),
                        (ln_val, f"{ln_val:.2f} GiB/s", C_LANCE),
                        (pq_val, f"{pq_val:.2f} GiB/s", C_SLATE),
                    ],
                )
            )
        _write_svg(
            out_dirs,
            "08_h200_gpu_tensor_h2d.svg",
            _render_grouped_hbar_chart(
                title="NVIDIA H200 GPU Tensor Loading (Host-to-Device)",
                subtitle="Warm tensor load → H200 VRAM across 4 ML dtypes (1.9–3.7× Vortex, 1.5–3.0× Safetensors, 10–24× Parquet)",
                footer="Source: benchmarks/results/4xh200/litdata_vs_world.json (4×H200 96 vCPU, CUDA 13.2)",
                groups=groups,
                legend=[
                    ("LitData v2", C_LDV2),
                    ("Safetensors (sharded)", C_ARROW),
                    ("Vortex (mmap)", C_VORTEX),
                    ("Lance v2", C_LANCE),
                    ("Parquet (Snappy)", C_SLATE),
                ],
                unit_label="End-to-End Tensor Load → H200 GPU Throughput (GiB/s)",
                left_pad=215,
                right_pad=120,
            ),
        )
        written.append("08_h200_gpu_tensor_h2d.svg")

    # 09. Multi-SKU H200 Hardware Scaling (Out of the Box, Zero Manual Flags)
    if sku_dir is not None:
        sku_specs = [
            ("1xh200", "1× H200 (24 vCPU · 108 GiB)"),
            ("2xh200", "2× H200 (48 vCPU · 216 GiB)"),
            ("4xh200", "4× H200 (96 vCPU · 433 GiB)"),
            ("8xh200", "8× H200 (192 vCPU · 866 GiB)"),
        ]
        sku_groups: list[tuple[str, list[tuple[float, str, str]]]] = []
        for sk, label in sku_specs:
            vp = sku_dir / sk / "resource_verify.json"
            if not vp.exists():
                continue
            d = json.loads(vp.read_text())
            zf = d.get("zero_flag_defaults", {})
            warm_snap = zf.get("snapshot_warm_nvme", {}).get("img_per_s", 0.0)
            cold_snap = zf.get("snapshot_cold_r2", {}).get("img_per_s", 0.0)
            ddp = zf.get("ddp_h2d", {})
            w14 = ddp.get("py314t_warm_nvme", {})
            w13 = ddp.get("py313_warm_nvme", {})
            c13 = ddp.get("py313_cold_r2", {})
            bars: list[tuple[float, str, str]] = []
            if w14.get("agg_img_per_s", 0) > 0:
                bars.append(
                    (
                        w14["agg_img_per_s"],
                        f"{w14['agg_img_per_s']:,.0f} img/s ({w14['peak_rss_mib'] / 1024:.1f} GiB RSS)",
                        C_LDV2,
                    )
                )
            if warm_snap > 0:
                bars.append((warm_snap, f"{warm_snap:,.0f} img/s", C_GREEN))
            if w13.get("agg_img_per_s", 0) > 0:
                bars.append((w13["agg_img_per_s"], f"{w13['agg_img_per_s']:,.0f} img/s", C_LDV2_ALT))
            if c13.get("agg_img_per_s", 0) > 0:
                bars.append((c13["agg_img_per_s"], f"{c13['agg_img_per_s']:,.0f} img/s", C_WDS))
            if cold_snap > 0:
                bars.append((cold_snap, f"{cold_snap:,.0f} img/s", C_LDV2_ENC))
            if bars:
                sku_groups.append((label, bars))

        if sku_groups:
            _write_svg(
                out_dirs,
                "09_gpu_node_scaling.svg",
                _render_grouped_hbar_chart(
                    title="Out-of-the-Box GPU Node Scaling (1× to 8× H200)",
                    subtitle="Live Cloudflare R2 + Warm NVMe + multi-GPU DDP CUDA H2D · zero manual flags",
                    footer="Source: benchmarks/results/{1xh200,2xh200,4xh200,8xh200}/resource_verify.json",
                    groups=sku_groups,
                    legend=[
                        ("DDP Py3.14t (Warm)", C_LDV2),
                        ("Snapshot (Warm NVMe)", C_GREEN),
                        ("DDP Py3.13 (Warm)", C_LDV2_ALT),
                        ("DDP Py3.13 (Cold R2)", C_WDS),
                        ("Snapshot (Cold R2)", C_LDV2_ENC),
                    ],
                    unit_label="Sustained Throughput (images / sec, aggregate across all GPUs on node)",
                    left_pad=245,
                    right_pad=215,
                ),
            )
            written.append("09_gpu_node_scaling.svg")

    # 10. Hot Page-Cache Full-Table Scan Leaderboard
    if s1:
        hot = s1["suites"]["storage"]["full_scan_hot"]
        rows_h = sorted(
            [
                (_display_name(k), v["mib_s"], f"{v['mib_s']:,.1f} MiB/s", _color_for(k))
                for k, v in hot.items()
                if v.get("mib_s", 0) > 0
            ],
            key=lambda x: x[1],
            reverse=True,
        )
        _write_svg(
            out_dirs,
            "10_nvme_hot_scan.svg",
            _render_hbar_chart(
                title="Hot Page-Cache Full-Table Scan Leaderboard",
                subtitle="Warm Linux page cache · 500k rows × 10 cols (154.5 MiB) · 8×H200 (192 vCPU)",
                footer="Source: benchmarks/results/8xh200/suite1_storage_nvme.json (8×H200 baremetal)",
                items=rows_h,
                unit_label="Hot Scan Throughput (MiB/s)",
                left_pad=235,
                right_pad=135,
            ),
        )
        written.append("10_nvme_hot_scan.svg")

    # 11. Cold Random take(256) Across 8 Data Distributions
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
            "11_random_take256_distributions.svg",
            _render_grouped_hbar_chart(
                title="Cold Random take(256) Across 8 Data Distributions",
                subtitle="1M rows (scalars/strings), 100k rows (embeddings/tokens) · LitData v2 wins 8/8 (log₁₀ latency)",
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
                right_pad=115,
            ),
        )
        written.append("11_random_take256_distributions.svg")

    # 12. HuggingFace Hub Streaming Throughput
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
                    f"{name} ({ds['modality'].replace('nested_text', 'nested')})",
                    [
                        (v2_r, f"{v2_r:,.0f} rows/s ({ds['v2_vs_pq']:.2f}× pq, {ds['v2_vs_hf']:.1f}× hf)", C_LDV2),
                        (pq_r, f"{pq_r:,.0f} rows/s", C_LDV2_ENC),
                        (hf_r, f"{hf_r:,.0f} rows/s", C_SLATE),
                    ],
                )
            )
        _write_svg(
            out_dirs,
            "12_hf_hub_streaming.svg",
            _render_grouped_hbar_chart(
                title="HuggingFace Hub Streaming Throughput",
                subtitle="25k rows/split across 8 real Hub datasets · LitData v2 vs Parquet hf:// vs HF streaming (log₁₀)",
                footer="Source: benchmarks/results/8xh200/hf_hub_v2.json (8×H200 baremetal)",
                groups=groups,
                legend=[
                    ("LitData v2 (optimized)", C_LDV2),
                    ("LitData Parquet (hf://)", C_LDV2_ENC),
                    ("HF datasets (streaming)", C_SLATE),
                ],
                unit_label="Throughput (rows / sec, log₁₀ scale)",
                log_scale=True,
                left_pad=245,
                right_pad=245,
            ),
        )
        written.append("12_hf_hub_streaming.svg")

    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate standalone SVG benchmark charts (1 chart per .svg).")
    ap.add_argument("--results-dir", default="benchmarks/results/8xh200")
    ap.add_argument("--sku-dir", default="benchmarks/results")
    ap.add_argument("--out-dir", action="append", default=[])
    args = ap.parse_args()

    out_dirs = [Path(d) for d in args.out_dir] if args.out_dir else [Path("docs/source/_static/images/benchmarks/svg")]
    sku_dir = Path(args.sku_dir) if args.sku_dir else None
    print(
        f"Generating standalone SVG charts from {args.results_dir} (sku={sku_dir}) -> {[str(d) for d in out_dirs]}",
        flush=True,
    )
    written = generate_all(Path(args.results_dir), out_dirs, sku_dir=sku_dir)
    print(f"Generated {len(written)} standalone SVG charts.", flush=True)


if __name__ == "__main__":
    main()
