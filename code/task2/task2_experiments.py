#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from task2 import (
    _compute_histogram,
    _local_histogram_equalization_with_window,
    histogram_equalization,
    local_histogram_equalization,
)


def _cdf_from_hist(hist: np.ndarray) -> np.ndarray:
    return np.cumsum(hist).astype(np.float64) / float(hist.sum())


def _plot_hist_and_cdf(img: np.ndarray, title_prefix: str, out_path: Path) -> None:
    hist = _compute_histogram(img)
    cdf = _cdf_from_hist(hist)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].bar(np.arange(256), hist, width=1.0)
    axes[0].set_title(f"{title_prefix} histogram")
    axes[0].set_xlim(0, 255)
    axes[1].plot(np.arange(256), cdf)
    axes[1].set_title(f"{title_prefix} CDF")
    axes[1].set_xlim(0, 255)
    axes[1].set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="task2_outputs")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot open image: {args.image}")

    global_eq = histogram_equalization(img)
    local_default = local_histogram_equalization(img)
    local_w15 = _local_histogram_equalization_with_window(img, window_size=15, padding_mode="reflect")
    local_w31 = _local_histogram_equalization_with_window(img, window_size=31, padding_mode="reflect")
    local_w63 = _local_histogram_equalization_with_window(img, window_size=63, padding_mode="reflect")

    cv2.imwrite(str(output_dir / "global_equalization.png"), global_eq)
    cv2.imwrite(str(output_dir / "local_equalization_default.png"), local_default)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    panels = [
        ("Original", img),
        ("Global HE", global_eq),
        ("Local HE (w=15)", local_w15),
        ("Local HE (w=31)", local_w31),
        ("Local HE (w=63)", local_w63),
        ("Local HE default", local_default),
    ]
    for ax, (title, panel_img) in zip(axes.ravel(), panels):
        ax.imshow(panel_img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "task2_comparison_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    _plot_hist_and_cdf(img, "Original", output_dir / "original_hist_cdf.png")
    _plot_hist_and_cdf(global_eq, "Global HE", output_dir / "global_hist_cdf.png")
    _plot_hist_and_cdf(local_w31, "Local HE (w=31)", output_dir / "local31_hist_cdf.png")

    with (output_dir / "task2_summary.csv").open("w", encoding="utf-8") as f:
        f.write("setting,mean,std,min,max\n")
        for name, arr in [
            ("original", img),
            ("global_he", global_eq),
            ("local_w15", local_w15),
            ("local_w31", local_w31),
            ("local_w63", local_w63),
        ]:
            f.write(f"{name},{arr.mean():.4f},{arr.std():.4f},{int(arr.min())},{int(arr.max())}\n")

    print(f"Saved Task 2 outputs to: {output_dir}")


if __name__ == "__main__":
    main()
