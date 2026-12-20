"""Make the README model-comparison chart (light and dark PNGs).

Validation mAP@0.5 per seed-0 run, as a dot plot so the axis does not have to start at 0.
Filled dots are course runs (eligible for selection); hollow dots are post-freeze,
validation-only follow-ups (CONTEXT.md §8).

    python scripts/make_readme_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "readme"

# (label, family, val mAP@0.5, GFLOPs at 640 px, post_freeze, note)
RUNS = [
    ("YOLO26n @800", "YOLO26n", 0.562, 6.24, True, ""),
    ("YOLO26n @640", "YOLO26n", 0.536, 6.24, True, ""),
    ("YOLO11n @800", "YOLO11n", 0.534, 6.67, False, "selected · test 0.530"),
    ("YOLO11n @640", "YOLO11n", 0.524, 6.60, False, "control"),
    ("YOLOv8n @640", "YOLOv8n", 0.516, 8.75, False, ""),
    ("YOLO11n + P2 @640", "YOLO11n", 0.503, 10.46, False, ""),
    ("YOLO11n + attention @640", "YOLO11n", 0.501, 10.72, False, ""),
    ("YOLO11n + P2 + attn @800", "YOLO11n", 0.479, 14.61, True, ""),
]
CONTROL = 0.524

# Reference palette slots 1-3 (validated all-pairs, light and dark) and chart ink.
THEMES = {
    "light": dict(
        surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781",
        grid="#e1e0d9", axis="#c3c2b7",
        fam={"YOLO11n": "#2a78d6", "YOLO26n": "#eb6834", "YOLOv8n": "#1baf7a"},
    ),
    "dark": dict(
        surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", muted="#898781",
        grid="#2c2c2a", axis="#383835",
        fam={"YOLO11n": "#3987e5", "YOLO26n": "#d95926", "YOLOv8n": "#199e70"},
    ),
}


def draw(mode: str) -> Path:
    t = THEMES[mode]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(10, 4.9), dpi=200)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])

    n = len(RUNS)
    ys = list(range(n))[::-1]
    for y, (label, fam, m, gf, post, note) in zip(ys, RUNS):
        c = t["fam"][fam]
        ax.hlines(y, 0.47, m, color=t["grid"], lw=1, zorder=1)
        ax.scatter(m, y, s=110, zorder=3, linewidths=2.2,
                   facecolors=t["surface"] if post else c, edgecolors=c)
        ax.text(m + 0.0028, y, f"{m:.3f}", va="center", ha="left", color=t["ink"],
                fontsize=10.5, fontweight="bold")
        ax.text(0.5935, y, f"{gf:.1f}", va="center", ha="right", color=t["muted"], fontsize=10)
        if note:
            ax.text(m + 0.0028 + 0.0115, y, note, va="center", ha="left", color=t["ink2"], fontsize=9.5)

    ax.axvline(CONTROL, color=t["axis"], lw=1.2, ls=(0, (4, 3)), zorder=0)
    ax.text(CONTROL, n - 0.35, "YOLO11n @640 control", ha="center", va="bottom",
            color=t["muted"], fontsize=9)
    ax.text(0.5935, n - 0.35, "GFLOPs*", ha="right", va="bottom", color=t["muted"], fontsize=9)

    ax.set_yticks(ys, [r[0] for r in RUNS], color=t["ink"])
    ax.set_xlim(0.47, 0.595)
    ax.set_ylim(-0.6, n - 0.1)
    ax.set_xticks([0.48, 0.50, 0.52, 0.54, 0.56])
    ax.tick_params(axis="x", colors=t["muted"], length=0)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xlabel("Validation mAP@0.5 (seed 0)", color=t["ink2"], labelpad=8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    ax.grid(axis="x", color=t["grid"], lw=0.8, zorder=0)
    ax.set_axisbelow(True)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", ms=9, mew=2, color=t["fam"][f], label=f)
               for f in ("YOLO11n", "YOLO26n", "YOLOv8n")]
    handles += [
        Line2D([], [], marker="o", ls="", ms=9, mew=2, color=t["muted"], label="course run"),
        Line2D([], [], marker="o", ls="", ms=9, mew=2, color=t["muted"],
               markerfacecolor=t["surface"], label="post-freeze, val only"),
    ]
    leg = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.42, -0.17), ncol=5,
                    frameon=False, fontsize=9.5, handletextpad=0.3, columnspacing=1.3)
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])

    fig.text(0.01, 0.015, "* GFLOPs as reported by the training profiler (measured at 640 px for every run).",
             color=t["muted"], fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"model_comparison_{mode}.png"
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)
    return path


if __name__ == "__main__":
    for mode in THEMES:
        print(draw(mode).relative_to(ROOT))
