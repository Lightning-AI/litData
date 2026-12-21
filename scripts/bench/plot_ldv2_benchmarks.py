"""Generate publication-grade LitData v2 & litdata-rs H200 benchmark charts.

Outputs PNG charts into `docs/source/_static/images/benchmarks/` for use in
README.md and rust/litdata-rs/README.md.

Usage:
    uv run --with matplotlib python3 scripts/bench/plot_ldv2_benchmarks.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "source" / "_static" / "images" / "benchmarks"

# Palette: crisp dark slate card that looks sharp on both GitHub Light and Dark themes.
BG_FIG = "#0B1120"
BG_AX = "#111A2E"
GRID = "#1E293B"
SPINE = "#334155"
TEXT_PRIMARY = "#F8FAFC"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#64748B"

PURPLE = "#8B5CF6"  # Lightning primary (LitData v2 / Py3.14t)
PURPLE_LIGHT = "#A78BFA"
CYAN = "#06B6D4"  # Secondary accent (LitData v2 BP+LZ4 / Py3.13 / Warm Cache)
EMERALD = "#10B981"  # Speedup / savings callout / AES-256-GCM
AMBER = "#F59E0B"  # Parquet comparison
SLATE_BAR = "#475569"  # Legacy LitData v1 / pure Python baseline


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "figure.facecolor": BG_FIG,
            "axes.facecolor": BG_AX,
            "axes.edgecolor": SPINE,
            "axes.labelcolor": TEXT_PRIMARY,
            "text.color": TEXT_PRIMARY,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_PRIMARY,
            "grid.color": GRID,
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "axes.titleweight": "bold",
        }
    )


def _style_ax(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.set_facecolor(BG_AX)
    ax.grid(True, axis=grid_axis, zorder=0, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)


def _badge(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    color: str = EMERALD,
    fontsize: float = 8.6,
    ha: str = "center",
) -> None:
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color="#041511" if color == EMERALD else "#FFFFFF",
        bbox={"boxstyle": "round,pad=0.25,rounding_size=0.32", "facecolor": color, "edgecolor": "none"},
        zorder=10,
    )


def chart_pretrain_throughput() -> Path:
    """Chart 1: Local NVMe Pretrain Streaming — LitData v2 vs v1 across DOP & Py3.13/Py3.14t."""
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.2), gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]})
    fig.subplots_adjust(left=0.055, right=0.985, top=0.79, bottom=0.16, wspace=0.25)

    fig.suptitle(
        "LitData v2 vs v1 — Local NVMe Pretrain Streaming (NVIDIA H200, backend='thread')",
        fontsize=13.8,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.95,
    )
    fig.text(
        0.5,
        0.88,
        "Pure NVMe (zero FUSE)  ·  text_4096: 8 GiB, TokensLoader(4096), bs=64  ·  "
        "vlm_mammoth: 7 GiB, 216 KiB/sample, bs=16  ·  Py3.14t GIL=0 & Py3.13 GIL",
        ha="center",
        fontsize=9.3,
        color=TEXT_SECONDARY,
    )

    # Panel A: text_4096 Py3.14t GIL=0 scaling across DOP=1, 4, 16, 32
    ax = axes[0]
    _style_ax(ax, grid_axis="y")
    labels = ["DOP=1", "DOP=4", "DOP=16", "DOP=32"]
    v2_vals = [411.2, 1444.5, 1493.9, 1407.3]
    v1_vals = [144.5, 509.5, 1330.6, 1375.3]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, v2_vals, w, label="LitData v2 (Py3.14t)", color=PURPLE, zorder=3)
    b2 = ax.bar(x + w / 2, v1_vals, w, label="LitData v1 (Py3.14t)", color=SLATE_BAR, zorder=3)
    ax.set_title("text_4096 — Py3.14t GIL=0 (k samp/s)", fontsize=10.8, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylabel("Thousand samples / sec (higher is better)", fontsize=9.0, color=TEXT_SECONDARY)
    ax.set_ylim(0, 1960)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)

    notes_v2 = ["411k\n1.68 BTok/s", "1,445k\n5.92 BTok/s", "1,494k\n6.12 BTok/s", "1,407k\n5.76 BTok/s"]
    for idx_b, (bar, txt) in enumerate(zip(b1, notes_v2)):
        ax.text(
            bar.get_x() + bar.get_width() / 2 - (0.04 if idx_b == 3 else 0.0),
            bar.get_height() + (55 if idx_b == 3 else 26),
            txt,
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=PURPLE_LIGHT,
        )
    for idx_b, (bar, val) in enumerate(zip(b2, v1_vals)):
        ax.text(
            bar.get_x() + bar.get_width() / 2 + (0.06 if idx_b == 3 else 0.0),
            bar.get_height() + 24,
            f"{val:,.0f}k",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=TEXT_SECONDARY,
        )
    _badge(ax, 0 - w / 2, 205, "2.85×", EMERALD, fontsize=8.0)
    _badge(ax, 1 - w / 2, 720, "2.84×", EMERALD, fontsize=8.0)
    _badge(ax, 2 - w / 2, 740, "1.12×", EMERALD, fontsize=8.0)

    # Panel B: vlm_mammoth Py3.14t GIL=0 scaling across DOP=1, 4, 16, 64
    ax = axes[1]
    _style_ax(ax, grid_axis="y")
    labels_vlm = ["DOP=1", "DOP=4", "DOP=16", "DOP=64"]
    v2_vlm = [518.8, 406.5, 399.4, 346.5]
    v1_vlm = [24.7, 88.6, 226.5, 172.9]
    b1 = ax.bar(x - w / 2, v2_vlm, w, label="LitData v2 zero-copy mmap", color=CYAN, zorder=3)
    b2 = ax.bar(x + w / 2, v1_vlm, w, label="LitData v1", color=SLATE_BAR, zorder=3)
    ax.set_title("vlm_mammoth — Py3.14t GIL=0 (k samp/s)", fontsize=10.8, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_vlm, fontsize=9.2)
    ax.set_ylim(0, 650)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)

    vlm_notes = ["518.8k\n107 GiB/s", "406.5k\n84 GiB/s", "399.4k\n83 GiB/s", "346.5k\n72 GiB/s"]
    for bar, txt in zip(b1, vlm_notes):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 10,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#67E8F9",
        )
    for bar, val in zip(b2, v1_vlm):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 10,
            f"{val:.0f}k",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=TEXT_SECONDARY,
        )
    _badge(ax, 0 - w / 2, 260, "21.0×", EMERALD, fontsize=8.0)
    _badge(ax, 1 - w / 2, 205, "4.59×", EMERALD, fontsize=8.0)
    _badge(ax, 2 - w / 2, 200, "1.76×", EMERALD, fontsize=8.0)
    _badge(ax, 3 - w / 2, 175, "2.00×", EMERALD, fontsize=8.0)

    # Panel C: Standard Python 3.13 (GIL=True, thread) — GIL-free Rust engine dominance
    ax = axes[2]
    _style_ax(ax, grid_axis="x")
    p313_labels = ["vlm DOP=16", "vlm DOP=4", "text DOP=16", "text DOP=4"]
    p313_v2 = [194.9, 262.5, 540.1, 648.7]
    p313_v1 = [19.2, 20.0, 67.7, 72.9]
    y = np.arange(len(p313_labels))
    h = 0.36
    ax.barh(y + h / 2, p313_v2, h, label="LitData v2 (Py3.13 GIL)", color=EMERALD, zorder=3)
    ax.barh(y - h / 2, p313_v1, h, label="LitData v1 (Py3.13)", color=SLATE_BAR, zorder=3)
    ax.set_title("Standard Py3.13 GIL — thread (k samp/s)", fontsize=10.8, pad=12)
    ax.set_yticks(y)
    ax.set_yticklabels(p313_labels, fontsize=9.0)
    ax.set_xlabel("Thousand samples / sec (higher is better)", fontsize=9.0, color=TEXT_SECONDARY)
    ax.set_xlim(0, 940)
    ax.legend(frameon=False, loc="lower right", fontsize=8.3)

    ratios = ["10.1×", "13.1×", "8.0×", "8.9×"]
    for i, (m2, m1, r) in enumerate(zip(p313_v2, p313_v1, ratios)):
        ax.text(m2 + 12, i + h / 2, f"{m2:.1f}k ({r})", va="center", fontsize=8.1, fontweight="bold", color=EMERALD)
        ax.text(m1 + 12, i - h / 2, f"{m1:.1f}k", va="center", fontsize=7.9, color=TEXT_SECONDARY)

    out = OUT_DIR / "ldv2_pretrain_throughput.png"
    fig.savefig(out, dpi=220, facecolor=BG_FIG)
    plt.close(fig)
    return out


def chart_format_comparison() -> Path:
    """Chart 2: Storage Format Benchmarks — LitData v2 vs Parquet vs LitData v1."""
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.subplots_adjust(left=0.12, right=0.975, top=0.79, bottom=0.16, wspace=0.45)

    fig.suptitle(
        "Storage Format Benchmarks — LitData v2 vs Parquet vs v1 (H200 NVMe, Py3.14t GIL=0)",
        fontsize=13.6,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.95,
    )
    fig.text(
        0.5,
        0.88,
        "scripts/bench/bench_ldv2_e2e.py  ·  100k rows × 17 heterogeneous columns "
        "(30.9 MiB logical, 5k rows/chunk)  ·  higher is better",
        ha="center",
        fontsize=9.3,
        color=TEXT_SECONDARY,
    )

    # Panel 1: Sequential Write (MiB/s)
    ax = axes[0]
    _style_ax(ax, grid_axis="x")
    names = ["LitData v1", "Parquet", "LitData v2\n(BP+LZ4)", "LitData v2\n(NONE)", "LitData v2\n(AES-256-GCM)"]
    vals = [5.3, 68.9, 1356.9, 1622.4, 2009.5]
    colors = [SLATE_BAR, AMBER, CYAN, PURPLE, EMERALD]
    y = np.arange(len(names))
    bars = ax.barh(y, vals, height=0.60, color=colors, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.0)
    ax.set_title("Sequential Write (MiB/s)", fontsize=11, pad=10)
    ax.set_xlim(0, 3650)
    notes_w = [
        "5.3",
        "68.9",
        "1,356.9  (19.7× Parquet)",
        "1,622.4  (23.5× Parquet)",
        "2,009.5  (29.2× Parquet*)",
    ]
    for bar, txt, i in zip(bars, notes_w, range(len(vals))):
        ax.text(
            vals[i] + 35,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            fontsize=8.0,
            fontweight="bold" if i >= 2 else "normal",
            color=TEXT_PRIMARY if i >= 2 else TEXT_SECONDARY,
        )

    # Panel 2: Full Scan Read (MiB/s)
    ax = axes[1]
    _style_ax(ax, grid_axis="x")
    names2 = ["LitData v1", "Parquet", "LitData v2\n(BP+LZ4)", "LitData v2\n(AES-256-GCM)", "LitData v2\n(NONE)"]
    vals2 = [16.3, 535.7, 1469.9, 1497.1, 1814.7]
    colors2 = [SLATE_BAR, AMBER, CYAN, EMERALD, PURPLE]
    y2 = np.arange(len(names2))
    bars2 = ax.barh(y2, vals2, height=0.60, color=colors2, zorder=3)
    ax.set_yticks(y2)
    ax.set_yticklabels(names2, fontsize=9.0)
    ax.set_title("Full Scan Read (MiB/s)", fontsize=11, pad=10)
    ax.set_xlim(0, 3400)
    notes2 = [
        "16.3",
        "535.7",
        "1,469.9",
        "1,497.1  (2.79× Parquet*)",
        "1,814.7  (3.39× Parquet)",
    ]
    for bar, txt, i in zip(bars2, notes2, range(len(vals2))):
        ax.text(
            vals2[i] + 35,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            fontsize=8.1,
            fontweight="bold" if i >= 2 else "normal",
            color=TEXT_PRIMARY if i >= 2 else TEXT_SECONDARY,
        )
    ax.text(
        0.02,
        -0.17,
        "*Encrypted LitData v2 vs unencrypted Parquet",
        transform=ax.transAxes,
        fontsize=7.8,
        color=TEXT_MUTED,
    )

    # Panel 3: Column Projection (1/17 cols) & Sidecar Join (M rows/s)
    ax = axes[2]
    _style_ax(ax, grid_axis="x")
    names3 = [
        "LitData v1\n(full row)",
        "LitData v2 +\n.col.ld2 Sidecar",
        "Parquet\n(1/17 col)",
        "LitData v2 mmap\n(1/17 col)",
    ]
    vals3 = [0.053, 20.87, 29.36, 33.23]
    colors3 = [SLATE_BAR, CYAN, AMBER, PURPLE]
    y3 = np.arange(len(names3))
    bars3 = ax.barh(y3, vals3, height=0.58, color=colors3, zorder=3)
    ax.set_yticks(y3)
    ax.set_yticklabels(names3, fontsize=9.0)
    ax.set_title("1/17 Column Projection (M rows/s)", fontsize=11, pad=10)
    ax.set_xlim(0, 62)
    notes3 = [
        "0.053M  (53k)",
        "20.87M  (80.3× less write)",
        "29.36M  (3.41 ms)",
        "33.23M  (626.5× vs v1)",
    ]
    for bar, txt, i in zip(bars3, notes3, range(len(vals3))):
        ax.text(
            vals3[i] + 0.8,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            fontsize=8.1,
            fontweight="bold" if i in (1, 3) else "normal",
            color=TEXT_PRIMARY if i in (1, 3) else TEXT_SECONDARY,
        )

    out = OUT_DIR / "ldv2_format_comparison.png"
    fig.savefig(out, dpi=220, facecolor=BG_FIG)
    plt.close(fig)
    return out


def chart_cloud_and_io_reduction() -> Path:
    """Chart 3: S3 Range Projection, Cold OS I/O Reduction & ImageNet-1.2M."""
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.79, bottom=0.17, wspace=0.30)

    fig.suptitle(
        "LitData v2 I/O & Vision Efficiency — Cloud Range Projection, Cold OS I/O & ImageNet-1.2M (8×H200)",
        fontsize=13.6,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.95,
    )
    fig.text(
        0.5,
        0.88,
        "HTTP/2 Range Coalescing + NVMe NodeCache  ·  "
        "Linux MADV_RANDOM cold /proc/self/io  ·  1.28M JPEGs (146.9 GB -> H200 cuda:0)",
        ha="center",
        fontsize=9.2,
        color=TEXT_SECONDARY,
    )

    # Panel 1: Direct Remote S3 Egress (MB, log scale)
    ax = axes[0]
    _style_ax(ax, grid_axis="y")
    s3_labels = [
        "Full-Row\nCold S3\n(all 7 cols)",
        "Projected 3 cols\nCold S3\n(Range GETs)",
        "Projected 3 cols\nWarm NVMe\nNodeCache",
    ]
    s3_mb = [278.43, 0.993, 0.001]  # 0.001 floor for log bar, labeled 0 B
    ax.bar(np.arange(3), s3_mb, width=0.52, color=[SLATE_BAR, PURPLE, EMERALD], zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(0.0005, 2500)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(s3_labels, fontsize=8.6)
    ax.set_ylabel("Remote S3 Egress (MB, log scale)", fontsize=9.0, color=TEXT_SECONDARY)
    ax.set_title("Direct Remote S3 Egress (278.2 MB)", fontsize=10.8, pad=10)

    ax.text(0, 278.43 * 1.45, "278.43 MB\n(0.918 s)", ha="center", va="bottom", fontsize=8.3, color=TEXT_SECONDARY)
    ax.text(
        1,
        0.993 * 1.55,
        "0.993 MB\n(0.795 s)",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color=PURPLE_LIGHT,
    )
    _badge(ax, 1, 28, "280.4× less\nS3 egress", EMERALD, fontsize=8.4)
    ax.text(
        2,
        0.004,
        "0 B remote\n0.049 s\n(335.6k rows/s\n16.3× faster)",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color=EMERALD,
    )

    # Panel 2: Linux Cold NVMe OS I/O (/proc/self/io read_bytes, log scale)
    ax = axes[1]
    _style_ax(ax, grid_axis="y")
    io_labels = ["Full Dataset\nOn Disk\n(64 chunks)", "LitData v2 Projected\n['id', 'score']\n(MADV_RANDOM)"]
    io_mib = [265.17, 0.75]
    ax.bar(np.arange(2), io_mib, width=0.46, color=[SLATE_BAR, CYAN], zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 2200)
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels(io_labels, fontsize=9.0)
    ax.set_ylabel("OS read_bytes after DONTNEED (MiB, log)", fontsize=9.0, color=TEXT_SECONDARY)
    ax.set_title("Cold NVMe OS I/O Reduction", fontsize=10.8, pad=10)
    ax.text(0, 265.17 * 1.45, "265.17 MiB\n(16,384 rows)", ha="center", va="bottom", fontsize=8.5, color=TEXT_SECONDARY)
    ax.text(
        1,
        0.75 * 1.55,
        "0.75 MiB\n(12.25 ms · 1.34M/s)",
        ha="center",
        va="bottom",
        fontsize=8.4,
        fontweight="bold",
        color="#67E8F9",
    )
    _badge(ax, 1, 45, "353.6× less\nOS disk I/O", EMERALD, fontsize=8.8)

    # Panel 3: ImageNet-1.2M (146.9 GB) Streaming to H200 cuda:0 (Py3.13 & Py3.14t)
    ax = axes[2]
    ax.set_visible(False)
    gs_sub = axes[2].get_subplotspec().subgridspec(2, 1, hspace=0.58)
    ax_top = fig.add_subplot(gs_sub[0])
    ax_bot = fig.add_subplot(gs_sub[1])

    _style_ax(ax_top, grid_axis="x")
    ax_top.barh([0, 1], [20848, 36895], height=0.58, color=[SLATE_BAR, PURPLE], zorder=3)
    ax_top.set_yticks([0, 1])
    ax_top.set_yticklabels(["LitData v1", "LitData v2"], fontsize=8.8)
    ax_top.set_xlim(0, 62500)
    ax_top.set_title("ImageNet-1.2M Py3.14t r=128 (img/s, ↑)", fontsize=9.8, pad=6)
    ax_top.text(20848 + 700, 0, "20,848 img/s", va="center", fontsize=8.0, color=TEXT_SECONDARY)
    ax_top.text(
        36895 + 700, 1, "36,895  (1.77×, 34.5s)", va="center", fontsize=8.0, fontweight="bold", color=PURPLE_LIGHT
    )

    _style_ax(ax_bot, grid_axis="x")
    ax_bot.barh([0, 1], [7601, 33396], height=0.58, color=[SLATE_BAR, EMERALD], zorder=3)
    ax_bot.set_yticks([0, 1])
    ax_bot.set_yticklabels(["LitData v1", "LitData v2"], fontsize=8.8)
    ax_bot.set_xlim(0, 62500)
    ax_bot.set_title("ImageNet-1.2M Py3.13 GIL r=32 (img/s, ↑)", fontsize=9.8, pad=6)
    ax_bot.text(7601 + 700, 0, "7,601 img/s", va="center", fontsize=8.0, color=TEXT_SECONDARY)
    ax_bot.text(33396 + 700, 1, "33,396  (4.39×, 38.1s)", va="center", fontsize=8.0, fontweight="bold", color=EMERALD)

    out = OUT_DIR / "ldv2_cloud_io_reduction.png"
    fig.savefig(out, dpi=220, facecolor=BG_FIG)
    plt.close(fig)
    return out


def chart_rust_serializers() -> Path:
    """Chart 4: High-ROI Rust Serializers A/B Speedup (LITDATA_USE_RUST=1 vs 0)."""
    fig, ax = plt.subplots(figsize=(12.2, 5.4))
    fig.subplots_adjust(left=0.25, right=0.95, top=0.80, bottom=0.14)

    fig.suptitle(
        "High-ROI Rust Serializers Speedup (LITDATA_USE_RUST=1 vs 0, Idle NVIDIA H200)",
        fontsize=13.8,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.95,
    )
    fig.text(
        0.5,
        0.88,
        "Pure-Rust SIMD zune-jpeg + EXIF + Rayon, binary JsonSerializer, "
        "NumpySerializer & GraphSerializer  ·  1.0× = pure Python",
        ha="center",
        fontsize=9.3,
        color=TEXT_SECONDARY,
    )

    _style_ax(ax, grid_axis="x")
    benchmarks = [
        "GraphSerializer (16-tensor unpack)",
        "JPEGSerializer (512×384 EXIF rot=6)",
        "NumpySerializer (header roundtrip)",
        "JsonSerializer convo loads",
        "JsonSerializer nested loads",
        "JsonSerializer convo dumps",
        "JPEGArraySerializer (8×384×384 Rayon)",
        "JsonSerializer nested dumps",
    ]
    py313 = [1.10, 1.18, 1.66, 2.96, 3.74, 5.29, 5.48, 7.63]
    py314t = [1.09, 1.27, 1.60, 2.86, 3.80, 5.82, 5.53, 6.57]
    lat_notes_14 = [
        "136 µs",
        "2.64 ms (zero PIL warn)",
        "5.85 µs",
        "2.64 µs",
        "2.46 µs",
        "2.17 µs",
        "2.39 ms (3,345 img/s)",
        "2.43 µs",
    ]

    y = np.arange(len(benchmarks))
    h = 0.36
    ax.axvline(1.0, color=TEXT_MUTED, linestyle=":", linewidth=1.2, zorder=2)
    ax.barh(y + h / 2, py314t, h, label="Python 3.14t (PYTHON_GIL=0)", color=PURPLE, zorder=3)
    ax.barh(y - h / 2, py313, h, label="Python 3.13 (GIL)", color=CYAN, zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels(benchmarks, fontsize=9.3)
    ax.set_xlabel("Speedup vs Pure Python (×, higher is better)", fontsize=9.5, color=TEXT_SECONDARY)
    ax.set_xlim(0, 9.6)
    ax.legend(frameon=False, loc="lower right", fontsize=9.3)

    for i, (s14, s13, note) in enumerate(zip(py314t, py313, lat_notes_14)):
        ax.text(
            s14 + 0.12,
            i + h / 2,
            f"{s14:.2f}×  ({note})",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=PURPLE_LIGHT,
        )
        ax.text(
            s13 + 0.12,
            i - h / 2,
            f"{s13:.2f}×",
            va="center",
            fontsize=8.2,
            color="#67E8F9",
        )

    out = OUT_DIR / "rust_serializers_speedup.png"
    fig.savefig(out, dpi=220, facecolor=BG_FIG)
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _setup_style()
    paths = [
        chart_pretrain_throughput(),
        chart_format_comparison(),
        chart_cloud_and_io_reduction(),
        chart_rust_serializers(),
    ]
    for p in paths:
        print(f"wrote {p} ({p.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
