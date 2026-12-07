"""Generate a presentation-ready pipeline diagram."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "hoopvision-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "hoopvision-xdg-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _box(axis, x, y, width, height, text, color):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.5,
        edgecolor="#1F2937",
        facecolor=color,
    )
    axis.add_patch(patch)
    axis.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=10)


def _arrow(axis, start, end, color="#4B5563", style="-"):
    axis.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.5,
            linestyle=style,
            color=color,
        )
    )


def create_method_diagram(output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(13.33, 7.5))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    fig.patch.set_facecolor("white")
    axis.text(
        0.04,
        0.94,
        "HoopVision: reproducible measurement and evaluation pipeline",
        fontsize=21,
        weight="bold",
    )
    axis.text(
        0.04,
        0.89,
        "Raw predictions are saved once; smoothing is the only variable in the core ablation.",
        fontsize=11,
        color="#4B5563",
    )

    _box(axis, 0.04, 0.46, 0.12, 0.16, "Fixed-camera\nshot video", "#E5E7EB")
    _box(axis, 0.22, 0.66, 0.15, 0.13, "YOLO pose\npretrained", "#DCEEFF")
    _box(axis, 0.22, 0.32, 0.15, 0.13, "YOLO sports ball\n+ association", "#FFF2CC")
    _box(axis, 0.43, 0.66, 0.15, 0.13, "Raw keypoints\n+ confidence", "#DCEEFF")
    _box(axis, 0.43, 0.32, 0.15, 0.13, "Raw centers, misses\n+ confidence", "#FFF2CC")
    _box(axis, 0.64, 0.66, 0.14, 0.13, "Centered smoothing\nw = 1, 3, 5, 9", "#E7F6E7")
    _box(axis, 0.64, 0.32, 0.14, 0.13, "Centered smoothing\nw = 1, 3, 5, 9", "#E7F6E7")
    _box(axis, 0.84, 0.66, 0.12, 0.13, "Elbow + knee\nangles", "#E8DDF8")
    _box(axis, 0.84, 0.32, 0.12, 0.13, "Projected arc +\nrelease angle", "#E8DDF8")

    for y in (0.725, 0.385):
        _arrow(axis, (0.16, 0.54), (0.22, y))
        _arrow(axis, (0.37, y), (0.43, y))
        _arrow(axis, (0.58, y), (0.64, y))
        _arrow(axis, (0.78, y), (0.84, y))

    _box(
        axis,
        0.22,
        0.07,
        0.18,
        0.13,
        "Human-reviewed labels\nvisible / occluded / missing",
        "#FDE2E2",
    )
    _box(axis, 0.49, 0.07, 0.17, 0.13, "Matched evaluation\n+ held-out arc points", "#FDE2E2")
    _box(
        axis,
        0.75,
        0.07,
        0.21,
        0.13,
        "Coverage + error + consistency\nSmoothing and fitting ablations",
        "#D9F2EC",
    )
    _arrow(axis, (0.40, 0.135), (0.49, 0.135), color="#B42318")
    _arrow(axis, (0.66, 0.135), (0.75, 0.135), color="#B42318")
    _arrow(axis, (0.71, 0.32), (0.60, 0.20), color="#B42318", style="--")
    _arrow(axis, (0.71, 0.66), (0.60, 0.20), color="#B42318", style="--")

    axis.text(
        0.04,
        0.015,
        "All angles are projected image-plane measurements unless the camera is calibrated.",
        fontsize=10,
        color="#6B7280",
    )
    fig.tight_layout(pad=0.8)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output
