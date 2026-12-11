"""Generate publication-grade LDV2 & litdata-rs H200 benchmark charts.

Outputs PNG charts into `docs/source/_static/images/benchmarks/` for use in
README.md, rust/litdata-rs/README.md, and PR summaries.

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

PURPLE = "#8B5CF6"  # Lightning primary (LDV2 / Py3.14t)
PURPLE_LIGHT = "#A78BFA"
CYAN = "#06B6D4"  # Secondary accent (LDV2 BP+LZ4 / Py3.13 / Warm Cache)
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
    fontsize: float = 9.0,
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
        bbox={"boxstyle": "round,pad=0.28,rounding_size=0.35", "facecolor": color, "edgecolor": "none"},
        zorder=10,
    )


def chart_pretrain_throughput() -> Path:
    """Chart 1: Local NVMe Pretrain Streaming — LDV2 vs LitData v1 (Py3.14t GIL=0, thread)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.15, 0.95]})
    fig.subplots_adjust(left=0.06, right=0.98, top=0.80, bottom=0.17, wspace=0.28)

    fig.suptitle(
        "LDV2 vs LitData v1 — Local NVMe Pretrain Streaming (NVIDIA H200, Py3.14t GIL=0, thread)",
        fontsize=14,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.95,
    )
    fig.text(
        0.5,
        0.885,
        "4.0 GiB datasets on pure NVMe (zero FUSE)  ·  text_4096: TokensLoader(4096), int32  ·  "
        "vlm_mammoth: 216 KiB/sample, zero-copy mmap",
        ha="center",
        fontsize=9.5,
        color=TEXT_SECONDARY,
    )

    # Panel A: text_4096 Throughput (k samp/s)
    ax = axes[0]
    _style_ax(ax, grid_axis="y")
    labels = ["DOP = 1\n(1 thread)", "DOP = 4\n(4 threads)"]
    v2_vals = [466.7, 1256.4]
    v1_vals = [147.5, 461.9]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, v2_vals, w, label="LDV2 (default)", color=PURPLE, zorder=3, edgecolor="none")
    b2 = ax.bar(x + w / 2, v1_vals, w, label="LitData v1", color=SLATE_BAR, zorder=3, edgecolor="none")
    ax.set_title("text_4096 Throughput (k samples/s)", fontsize=11, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Thousand samples / sec (higher is better)", fontsize=9.2, color=TEXT_SECONDARY)
    ax.set_ylim(0, 1580)
    ax.legend(frameon=False, loc="upper left", fontsize=8.8)

    notes_v2 = ["466.7k\n(1.91 BTok/s)", "1,256.4k\n(5.15 BTok/s\n19.6 GiB/s)"]
    for bar, txt in zip(b1, notes_v2):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 28,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=PURPLE_LIGHT,
        )
    for bar, val in zip(b2, v1_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 28,
            f"{val:.1f}k",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=TEXT_SECONDARY,
        )
    _badge(ax, 0 - w / 2, 466.7 * 0.50, "3.16×", EMERALD, fontsize=8.8)
    _badge(ax, 1 - w / 2, 1256.4 * 0.50, "2.72×", EMERALD, fontsize=8.8)

    # Panel B: vlm_mammoth Throughput (k samp/s)
    ax = axes[1]
    _style_ax(ax, grid_axis="y")
    v2_vlm = [1170.2, 1838.0]
    v1_vlm = [31.0, 86.0]
    b1 = ax.bar(x - w / 2, v2_vlm, w, label="LDV2 zero-copy mmap", color=CYAN, zorder=3)
    b2 = ax.bar(x + w / 2, v1_vlm, w, label="LitData v1", color=SLATE_BAR, zorder=3)
    ax.set_title("vlm_mammoth Throughput (k samples/s)", fontsize=11, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 2260)
    ax.legend(frameon=False, loc="upper left", fontsize=8.8)

    vlm_notes = ["1,170.2k\n(246.9 GiB/s\nTTFB 6.4 ms)", "1,838.0k\n(387.9 GiB/s\nTTFB 7.6 ms)"]
    for bar, txt in zip(b1, vlm_notes):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 36,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#67E8F9",
        )
    for bar, val in zip(b2, v1_vlm):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 36,
            f"{val:.1f}k",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=TEXT_SECONDARY,
        )
    _badge(ax, 0 - w / 2, 1170.2 * 0.50, "37.8×", EMERALD, fontsize=8.8)
    _badge(ax, 1 - w / 2, 1838.0 * 0.50, "21.4×", EMERALD, fontsize=8.8)

    # Panel C: Peak RSS Memory (MB, lower is better)
    ax = axes[2]
    _style_ax(ax, grid_axis="x")
    mem_labels = ["vlm DOP=4", "vlm DOP=1", "text DOP=4", "text DOP=1"]
    mem_v2 = [671, 672, 992, 749]
    mem_v1 = [1926, 1043, 4951, 4801]
    y = np.arange(len(mem_labels))
    h = 0.35
    ax.barh(y + h / 2, mem_v2, h, label="LDV2", color=EMERALD, zorder=3)
    ax.barh(y - h / 2, mem_v1, h, label="LitData v1", color=SLATE_BAR, zorder=3)
    ax.set_title("Peak RSS Memory (MB, lower is better)", fontsize=11, pad=12)
    ax.set_yticks(y)
    ax.set_yticklabels(mem_labels, fontsize=9.2)
    ax.set_xlabel("Peak RSS (MB)", fontsize=9.2, color=TEXT_SECONDARY)
    ax.set_xlim(0, 6200)
    ax.legend(frameon=False, loc="lower right", fontsize=8.6)

    ratios = ["2.9× less", "1.6× less", "5.0× less", "6.4× less"]
    for i, (m2, m1, r) in enumerate(zip(mem_v2, mem_v1, ratios)):
        ax.text(m2 + 90, i + h / 2, f"{m2:,} MB ({r})", va="center", fontsize=8.2, fontweight="bold", color=EMERALD)
        ax.text(m1 + 90, i - h / 2, f"{m1:,} MB", va="center", fontsize=8.0, color=TEXT_SECONDARY)

    out = OUT_DIR / "ldv2_pretrain_throughput.png"
    fig.savefig(out, dpi=220, facecolor=BG_FIG)
    plt.close(fig)
    return out


def chart_format_comparison() -> Path:
    """Chart 2: Storage Format Benchmarks — LDV2 vs Parquet vs LitData v1."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    fig.subplots_adjust(left=0.125, right=0.97, top=0.79, bottom=0.16, wspace=0.45)

    fig.suptitle(
        "Storage Format Benchmarks — LDV2 vs Parquet vs LitData v1 (NVIDIA H200 NVMe, Py3.14t GIL=0)",
        fontsize=13.8,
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
        fontsize=9.4,
        color=TEXT_SECONDARY,
    )

    # Panel 1: Sequential Write (MiB/s)
    ax = axes[0]
    _style_ax(ax, grid_axis="x")
    names = ["LitData v1", "Parquet", "LDV2\n(AES-256-GCM)", "LDV2\n(NONE)", "LDV2\n(BP+LZ4)"]
    vals = [5.3, 68.9, 126.4, 157.9, 172.4]
    colors = [SLATE_BAR, AMBER, EMERALD, CYAN, PURPLE]
    y = np.arange(len(names))
    bars = ax.barh(y, vals, height=0.60, color=colors, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.0)
    ax.set_title("Sequential Write (MiB/s)", fontsize=11, pad=10)
    ax.set_xlim(0, 315)
    for bar, val, i in zip(bars, vals, range(len(vals))):
        lbl = f"{val:.1f}" + ("  (2.50× Parquet)" if i == 4 else "")
        ax.text(
            val + 4,
            bar.get_y() + bar.get_height() / 2,
            lbl,
            va="center",
            fontsize=8.3,
            fontweight="bold" if i >= 2 else "normal",
            color=TEXT_PRIMARY if i >= 2 else TEXT_SECONDARY,
        )

    # Panel 2: Full Scan Read (MiB/s)
    ax = axes[1]
    _style_ax(ax, grid_axis="x")
    names2 = ["LitData v1", "Parquet", "LDV2\n(AES-256-GCM)", "LDV2\n(BP+LZ4)", "LDV2\n(NONE)"]
    vals2 = [16.3, 440.0, 1189.4, 1424.5, 1599.3]
    colors2 = [SLATE_BAR, AMBER, EMERALD, CYAN, PURPLE]
    y2 = np.arange(len(names2))
    bars2 = ax.barh(y2, vals2, height=0.60, color=colors2, zorder=3)
    ax.set_yticks(y2)
    ax.set_yticklabels(names2, fontsize=9.0)
    ax.set_title("Full Scan Read (MiB/s)", fontsize=11, pad=10)
    ax.set_xlim(0, 2950)
    notes2 = [
        "16.3",
        "440.0",
        "1,189.4  (2.70× Parquet*)",
        "1,424.5",
        "1,599.3  (3.63× Parquet)",
    ]
    for bar, txt, i in zip(bars2, notes2, range(len(vals2))):
        ax.text(
            vals2[i] + 35,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            fontsize=8.2,
            fontweight="bold" if i >= 2 else "normal",
            color=TEXT_PRIMARY if i >= 2 else TEXT_SECONDARY,
        )
    ax.text(
        0.02, -0.17, "*Encrypted LDV2 vs unencrypted Parquet", transform=ax.transAxes, fontsize=7.8, color=TEXT_MUTED
    )

    # Panel 3: Column Projection (1/17 cols) & Sidecar Join (M rows/s)
    ax = axes[2]
    _style_ax(ax, grid_axis="x")
    names3 = ["LitData v1\n(full row)", "LDV2 Base +\n.col.ld2 Sidecar", "LDV2 mmap\n(1/17 col)", "Parquet\n(1/17 col)"]
    vals3 = [0.053, 22.06, 29.10, 30.97]
    colors3 = [SLATE_BAR, CYAN, PURPLE, AMBER]
    y3 = np.arange(len(names3))
    bars3 = ax.barh(y3, vals3, height=0.58, color=colors3, zorder=3)
    ax.set_yticks(y3)
    ax.set_yticklabels(names3, fontsize=9.0)
    ax.set_title("1/17 Column Projection (M rows/s)", fontsize=11, pad=10)
    ax.set_xlim(0, 56)
    notes3 = [
        "0.053M  (52.7k)",
        "22.06M  (80× less write I/O)",
        "29.10M  (552.5× vs v1)",
        "30.97M",
    ]
    for bar, txt, i in zip(bars3, notes3, range(len(vals3))):
        ax.text(
            vals3[i] + 0.7,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            fontsize=8.2,
            fontweight="bold" if i in (1, 2) else "normal",
            color=TEXT_PRIMARY if i in (1, 2) else TEXT_SECONDARY,
        )

    out = OUT_DIR / "ldv2_format_comparison.png"
    fig.savefig(out, dpi=220, facecolor=BG_FIG)
    plt.close(fig)
    return out


def chart_cloud_and_io_reduction() -> Path:
    """Chart 3: Contract 3 S3 Range Projection, Cold OS I/O Reduction & ImageNet-1.2M."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.79, bottom=0.17, wspace=0.30)

    fig.suptitle(
        "LDV2 I/O & Memory Efficiency — Cloud Range Projection, Cold OS I/O & ImageNet-1.2M (8×H200)",
        fontsize=13.8,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.95,
    )
    fig.text(
        0.5,
        0.88,
        "Contract 3 HTTP/2 Range Coalescing + NVMe NodeCache  ·  "
        "Linux MADV_RANDOM cold /proc/self/io  ·  1.28M JPEGs (146.9 GB)",
        ha="center",
        fontsize=9.3,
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
    io_labels = ["Full Dataset\nOn Disk\n(64 chunks)", "LDV2 Projected\n['id', 'score']\n(MADV_RANDOM)"]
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

    # Panel 3: ImageNet-1.2M (146.9 GB) Streaming & Ingest RSS
    ax = axes[2]
    _style_ax(ax, grid_axis="y")
    ax.set_visible(False)
    gs_sub = axes[2].get_subplotspec().subgridspec(2, 1, hspace=0.58)
    ax_top = fig.add_subplot(gs_sub[0])
    ax_bot = fig.add_subplot(gs_sub[1])

    _style_ax(ax_top, grid_axis="x")
    ax_top.barh([0, 1], [12646, 17088], height=0.58, color=[SLATE_BAR, PURPLE], zorder=3)
    ax_top.set_yticks([0, 1])
    ax_top.set_yticklabels(["LitData v1", "LDV2"], fontsize=9.0)
    ax_top.set_xlim(0, 28500)
    ax_top.set_title("ImageNet-1.2M H200 Stream (img/s, ↑)", fontsize=10.0, pad=6)
    ax_top.text(12646 + 350, 0, "12,646 img/s", va="center", fontsize=8.2, color=TEXT_SECONDARY)
    ax_top.text(17088 + 350, 1, "17,088  (+35.1%)", va="center", fontsize=8.4, fontweight="bold", color=PURPLE_LIGHT)

    _style_ax(ax_bot, grid_axis="x")
    ax_bot.barh([0, 1], [150.99, 7.85], height=0.58, color=[SLATE_BAR, EMERALD], zorder=3)
    ax_bot.set_yticks([0, 1])
    ax_bot.set_yticklabels(["LitData v1", "LDV2"], fontsize=9.0)
    ax_bot.set_xlim(0, 205)
    ax_bot.set_title("ImageNet-1.2M Ingest Peak RSS (GB, ↓)", fontsize=10.0, pad=6)
    ax_bot.text(150.99 + 3, 0, "151.0 GB", va="center", fontsize=8.2, color=TEXT_SECONDARY)
    ax_bot.text(7.85 + 3, 1, "7.85 GB  (19.2× less RAM)", va="center", fontsize=8.5, fontweight="bold", color=EMERALD)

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
