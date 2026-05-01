#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate visual analysis assets for the face-swap report.

Outputs:
1. metrics_dashboard.png     - summary bar charts
2. metrics_timeline.png      - frame-level trend curves
3. keyframes_comparison.png  - original / swapped / diff montage
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORIGINAL_VIDEO = PROJECT_ROOT / "4_实验结果展示" / "原视频" / "person_A_original.mp4"
DEFAULT_SWAPPED_VIDEO = PROJECT_ROOT / "4_实验结果展示" / "换脸结果视频" / "swapped_result.mp4"
DEFAULT_METRICS_JSON = PROJECT_ROOT / "4_实验结果展示" / "换脸结果视频" / "metrics_summary.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "4_实验结果展示" / "换脸结果视频" / "可视化分析"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate visual analysis figures for report")
    parser.add_argument("--original", type=Path, default=DEFAULT_ORIGINAL_VIDEO)
    parser.add_argument("--swapped", type=Path, default=DEFAULT_SWAPPED_VIDEO)
    parser.add_argument("--metrics-json", type=Path, default=DEFAULT_METRICS_JSON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--frame-width", type=int, default=420, help="single preview frame width")
    parser.add_argument("--max-keyframes", type=int, default=4, help="number of keyframes to export")
    return parser.parse_args()


def ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_metrics(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_dashboard(metrics: Dict, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle("Face Swap Metrics Overview", fontsize=14)

    full_ssim = metrics["full_frame_metrics"]["ssim"]["mean"]
    roi_ssim = metrics["face_region_metrics"]["ssim"]["mean"]
    axes[0].bar(["Full Frame", "Face ROI"], [full_ssim, roi_ssim], color=["#4C78A8", "#F58518"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("SSIM Comparison")
    axes[0].set_ylabel("SSIM")
    for idx, value in enumerate([full_ssim, roi_ssim]):
        axes[0].text(idx, value + 0.02, f"{value:.4f}", ha="center", fontsize=10)

    full_psnr = metrics["full_frame_metrics"]["psnr_db"]["mean"]
    roi_psnr = metrics["face_region_metrics"]["psnr_db"]["mean"]
    axes[1].bar(["Full Frame", "Face ROI"], [full_psnr, roi_psnr], color=["#54A24B", "#E45756"])
    axes[1].set_title("PSNR Comparison")
    axes[1].set_ylabel("PSNR (dB)")
    for idx, value in enumerate([full_psnr, roi_psnr]):
        axes[1].text(idx, value + 0.5, f"{value:.2f}", ha="center", fontsize=10)

    change_ratio = metrics["full_frame_metrics"]["change_ratio_percent"]["mean"]
    temporal_gap = metrics["temporal_metrics"]["delta_gap_mean"]
    detect_rate = metrics["face_detection"]["swapped_detection_rate_percent"]
    vals = [change_ratio, temporal_gap, detect_rate]
    labels = ["Change %", "Temporal Gap", "Detection %"]
    axes[2].bar(labels, vals, color=["#72B7B2", "#B279A2", "#FF9DA6"])
    axes[2].set_title("Localization / Stability")
    for idx, value in enumerate(vals):
        axes[2].text(idx, value + max(vals) * 0.02 + 0.02, f"{value:.2f}", ha="center", fontsize=10)

    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_timeline(metrics: Dict, output_path: Path) -> List[int]:
    frame_series = metrics.get("frame_series", [])
    if not frame_series:
        raise ValueError("frame_series not found in metrics JSON, please rerun evaluate_swap_metrics.py")

    frame_idx = [int(item["frame_index"]) for item in frame_series]
    full_ssim = [item["full_ssim"] for item in frame_series]
    change_ratio = [item["change_ratio_percent"] for item in frame_series]
    delta_gap = [item.get("frame_delta_gap", 0.0) for item in frame_series]

    top_indices = np.argsort(change_ratio)[-4:][::-1]
    keyframes = [frame_idx[i] for i in top_indices]

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    fig.suptitle("Frame-level Metric Trends", fontsize=14)

    axes[0].plot(frame_idx, full_ssim, color="#4C78A8", linewidth=1.5)
    axes[0].set_ylabel("Full SSIM")
    axes[0].set_ylim(0.94, 1.001)
    axes[0].grid(alpha=0.25)

    axes[1].plot(frame_idx, change_ratio, color="#F58518", linewidth=1.5)
    axes[1].set_ylabel("Change Ratio %")
    axes[1].grid(alpha=0.25)

    axes[2].plot(frame_idx, delta_gap, color="#54A24B", linewidth=1.5)
    axes[2].set_ylabel("Frame Delta Gap")
    axes[2].set_xlabel("Frame Index")
    axes[2].grid(alpha=0.25)

    for ax in axes:
        for key in keyframes:
            ax.axvline(key, color="#999999", linestyle="--", linewidth=0.8, alpha=0.8)

    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return keyframes


def read_frame(capture: cv2.VideoCapture, frame_index: int) -> np.ndarray:
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError(f"failed to read frame {frame_index}")
    return frame


def resize_for_panel(frame: np.ndarray, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (width, new_h), interpolation=cv2.INTER_AREA)


def make_diff_heatmap(original: np.ndarray, swapped: np.ndarray) -> np.ndarray:
    diff = cv2.absdiff(original, swapped)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    heat = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    return heat


def put_label(frame: np.ndarray, text: str) -> np.ndarray:
    canvas = frame.copy()
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (255, 255, 255), -1)
    cv2.putText(canvas, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    return canvas


def stack_row(images: List[np.ndarray]) -> np.ndarray:
    max_h = max(img.shape[0] for img in images)
    padded = []
    for img in images:
        if img.shape[0] < max_h:
            pad = max_h - img.shape[0]
            img = cv2.copyMakeBorder(img, 0, pad, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        padded.append(img)
    return cv2.hconcat(padded)


def save_keyframes(original_video: Path, swapped_video: Path, output_path: Path, keyframes: List[int], frame_width: int) -> None:
    cap_original = cv2.VideoCapture(str(original_video))
    cap_swapped = cv2.VideoCapture(str(swapped_video))
    if not cap_original.isOpened() or not cap_swapped.isOpened():
        raise RuntimeError("failed to open videos for keyframe export")

    rows = []
    for frame_index in keyframes:
        original = resize_for_panel(read_frame(cap_original, frame_index), frame_width)
        swapped = resize_for_panel(read_frame(cap_swapped, frame_index), frame_width)
        if original.shape != swapped.shape:
            swapped = cv2.resize(swapped, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_AREA)
        heatmap = make_diff_heatmap(original, swapped)
        row = stack_row(
            [
                put_label(original, f"Original - frame {frame_index}"),
                put_label(swapped, f"Swapped - frame {frame_index}"),
                put_label(heatmap, f"Diff Heatmap - frame {frame_index}"),
            ]
        )
        rows.append(row)

    cap_original.release()
    cap_swapped.release()

    montage = rows[0]
    for row in rows[1:]:
        montage = cv2.vconcat([montage, row])
    cv2.imencode(".png", montage)[1].tofile(str(output_path))


def main() -> None:
    args = parse_args()
    ensure_output_dir(args.output_dir)
    metrics = load_metrics(args.metrics_json)

    dashboard_path = args.output_dir / "metrics_dashboard.png"
    timeline_path = args.output_dir / "metrics_timeline.png"
    keyframes_path = args.output_dir / "keyframes_comparison.png"

    save_dashboard(metrics, dashboard_path)
    keyframes = save_timeline(metrics, timeline_path)[: args.max_keyframes]
    save_keyframes(args.original, args.swapped, keyframes_path, keyframes, args.frame_width)

    print(f"saved: {dashboard_path}")
    print(f"saved: {timeline_path}")
    print(f"saved: {keyframes_path}")


if __name__ == "__main__":
    main()
