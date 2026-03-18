#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from task1 import _build_gaussian_kernel, _gaussian_filter_impl


def add_gaussian_noise(img: np.ndarray, sigma: float = 20.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float64) + rng.normal(0.0, sigma, size=img.shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def mse(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(diff * diff))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    value = mse(a, b)
    if value <= 1e-12:
        return float("inf")
    return float(20.0 * np.log10(255.0 / np.sqrt(value)))


def save_kernel_heatmaps(output_dir: Path) -> None:
    settings = [(5, 1.0), (5, 3.0), (7, 3.0)]
    fig, axes = plt.subplots(1, len(settings), figsize=(12, 4))
    for ax, (k, s) in zip(axes, settings):
        kernel = _build_gaussian_kernel(k, s)
        im = ax.imshow(kernel, cmap="viridis")
        ax.set_title(f"k={k}, sigma={s}")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "task1_kernel_heatmaps.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_filter_grid(img: np.ndarray, output_dir: Path) -> None:
    settings = [(5, 1.0), (5, 3.0), (7, 3.0)]
    fig, axes = plt.subplots(1, len(settings) + 1, figsize=(16, 4))
    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original")
    axes[0].axis("off")
    for idx, (k, s) in enumerate(settings, start=1):
        filtered = _gaussian_filter_impl(img, k, s, padding_mode="reflect")
        axes[idx].imshow(cv2.cvtColor(filtered, cv2.COLOR_BGR2RGB))
        axes[idx].set_title(f"k={k}, sigma={s}")
        axes[idx].axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "task1_filter_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_padding_comparison(img: np.ndarray, output_dir: Path) -> None:
    zero = _gaussian_filter_impl(img, 5, 1.0, padding_mode="zero")
    reflect = _gaussian_filter_impl(img, 5, 1.0, padding_mode="reflect")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, title, data in zip(
        axes,
        ["Original", "Zero padding", "Reflect padding"],
        [img, zero, reflect],
    ):
        ax.imshow(cv2.cvtColor(data, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "task1_padding_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_noise_comparison(img: np.ndarray, output_dir: Path) -> None:
    noisy = add_gaussian_noise(img, sigma=20.0)
    denoised = _gaussian_filter_impl(noisy, 5, 1.0, padding_mode="reflect")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, title, data in zip(
        axes,
        ["Original", "Noisy", "Denoised"],
        [img, noisy, denoised],
    ):
        ax.imshow(cv2.cvtColor(data, cv2.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "task1_noise_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    table_path = output_dir / "task1_metrics.csv"
    with table_path.open("w", encoding="utf-8") as f:
        f.write("setting,mse_to_original,psnr_to_original\n")
        for k, s in [(5, 1.0), (5, 3.0), (7, 3.0)]:
            filtered = _gaussian_filter_impl(img, k, s, padding_mode="reflect")
            f.write(f"reflect_k{k}_sigma{s},{mse(img, filtered):.4f},{psnr(img, filtered):.4f}\n")
        f.write(f"noisy,{mse(img, noisy):.4f},{psnr(img, noisy):.4f}\n")
        f.write(f"denoised_k5_sigma1,{mse(img, denoised):.4f},{psnr(img, denoised):.4f}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="task1_outputs")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot open image: {args.image}")

    save_kernel_heatmaps(output_dir)
    save_filter_grid(img, output_dir)
    save_padding_comparison(img, output_dir)
    save_noise_comparison(img, output_dir)
    print(f"Saved Task 1 outputs to: {output_dir}")


if __name__ == "__main__":
    main()
