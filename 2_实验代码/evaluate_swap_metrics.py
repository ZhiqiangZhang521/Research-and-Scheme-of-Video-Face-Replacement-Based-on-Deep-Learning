#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluate face-swap results with objective metrics that fit a course project.

The script compares the original video and the swapped video frame by frame and
reports:
1. Basic video metadata
2. Full-frame distortion metrics: MSE / PSNR / SSIM
3. Face-region distortion metrics based on Haar face detection
4. Change ratio to estimate how localized the modification is
5. Temporal stability metrics across consecutive frames
6. Face detection success rate on the swapped result
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORIGINAL_VIDEO = PROJECT_ROOT / "4_实验结果展示" / "原视频" / "person_A_original.mp4"
DEFAULT_SWAPPED_VIDEO = PROJECT_ROOT / "4_实验结果展示" / "换脸结果视频" / "swapped_result.mp4"
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "4_实验结果展示" / "换脸结果视频" / "metrics_summary.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate video face-swap results")
    parser.add_argument("--original", type=Path, default=DEFAULT_ORIGINAL_VIDEO, help="original video path")
    parser.add_argument("--swapped", type=Path, default=DEFAULT_SWAPPED_VIDEO, help="swapped video path")
    parser.add_argument("--sample-step", type=int, default=10, help="evaluate every Nth frame")
    parser.add_argument("--resize-width", type=int, default=640, help="resize width for metric computation")
    parser.add_argument("--diff-threshold", type=int, default=20, help="pixel threshold for change ratio")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON, help="where to save metrics")
    return parser.parse_args()


def open_video(path: Path) -> cv2.VideoCapture:
    if not path.exists():
        raise FileNotFoundError(f"video not found: {path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open video: {path}")
    return capture


def get_video_info(capture: cv2.VideoCapture) -> Dict[str, float]:
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = frames / fps if fps > 0 else 0.0
    return {
        "fps": fps,
        "frames": frames,
        "width": width,
        "height": height,
        "duration_seconds": duration,
    }


def resize_keep_ratio(frame: np.ndarray, target_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    if width <= target_width:
        return frame
    scale = target_width / float(width)
    target_height = max(1, int(round(height * scale)))
    return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)


def compute_mse(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    diff = gray_a.astype(np.float32) - gray_b.astype(np.float32)
    return float(np.mean(diff * diff))


def compute_psnr(mse: float) -> float:
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def compute_ssim(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    a = gray_a.astype(np.float64)
    b = gray_b.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu_a = a.mean()
    mu_b = b.mean()
    sigma_a = a.var()
    sigma_b = b.var()
    sigma_ab = ((a - mu_a) * (b - mu_b)).mean()

    numerator = (2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)
    denominator = (mu_a * mu_a + mu_b * mu_b + c1) * (sigma_a + sigma_b + c2)
    if abs(denominator) < 1e-12:
        return 1.0
    return float(numerator / denominator)


def detect_largest_face(detector: cv2.CascadeClassifier, gray: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda item: item[2] * item[3])
    return int(x), int(y), int(w), int(h)


def temporal_delta(prev_gray: Optional[np.ndarray], curr_gray: np.ndarray) -> Optional[float]:
    if prev_gray is None:
        return None
    return float(np.mean(np.abs(curr_gray.astype(np.float32) - prev_gray.astype(np.float32))))


def summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(mean(values)),
        "std": float(pstdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def main() -> None:
    args = parse_args()
    original_cap = open_video(args.original)
    swapped_cap = open_video(args.swapped)

    original_info = get_video_info(original_cap)
    swapped_info = get_video_info(swapped_cap)

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if detector.empty():
        raise RuntimeError("failed to load OpenCV Haar cascade face detector")

    full_mse_values: List[float] = []
    full_psnr_values: List[float] = []
    full_ssim_values: List[float] = []
    roi_mse_values: List[float] = []
    roi_psnr_values: List[float] = []
    roi_ssim_values: List[float] = []
    change_ratio_values: List[float] = []
    original_temporal_values: List[float] = []
    swapped_temporal_values: List[float] = []
    face_area_ratio_values: List[float] = []
    frame_series: List[Dict[str, float]] = []

    sampled_frames = 0
    face_frames_original = 0
    face_frames_swapped = 0
    roi_metric_frames = 0

    prev_original_gray: Optional[np.ndarray] = None
    prev_swapped_gray: Optional[np.ndarray] = None

    index = 0
    while True:
        ok_original, original_frame = original_cap.read()
        ok_swapped, swapped_frame = swapped_cap.read()
        if not ok_original or not ok_swapped:
            break

        if index % args.sample_step != 0:
            index += 1
            continue

        original_small = resize_keep_ratio(original_frame, args.resize_width)
        swapped_small = resize_keep_ratio(swapped_frame, args.resize_width)
        if original_small.shape != swapped_small.shape:
            swapped_small = cv2.resize(
                swapped_small,
                (original_small.shape[1], original_small.shape[0]),
                interpolation=cv2.INTER_AREA,
            )

        gray_original = cv2.cvtColor(original_small, cv2.COLOR_BGR2GRAY)
        gray_swapped = cv2.cvtColor(swapped_small, cv2.COLOR_BGR2GRAY)

        mse = compute_mse(gray_original, gray_swapped)
        full_mse_values.append(mse)
        full_psnr_values.append(compute_psnr(mse))
        full_ssim_values.append(compute_ssim(gray_original, gray_swapped))

        diff = cv2.absdiff(gray_original, gray_swapped)
        change_ratio = float(np.mean(diff > args.diff_threshold) * 100.0)
        change_ratio_values.append(change_ratio)

        face_original = detect_largest_face(detector, gray_original)
        face_swapped = detect_largest_face(detector, gray_swapped)
        if face_original is not None:
            face_frames_original += 1
        if face_swapped is not None:
            face_frames_swapped += 1

        if face_original is not None:
            x, y, w, h = face_original
            roi_original = gray_original[y : y + h, x : x + w]
            roi_swapped = gray_swapped[y : y + h, x : x + w]
            if roi_original.size > 0 and roi_swapped.size > 0 and roi_original.shape == roi_swapped.shape:
                roi_mse = compute_mse(roi_original, roi_swapped)
                roi_mse_values.append(roi_mse)
                roi_psnr_values.append(compute_psnr(roi_mse))
                roi_ssim_values.append(compute_ssim(roi_original, roi_swapped))
                face_area_ratio_values.append((w * h) / float(gray_original.shape[0] * gray_original.shape[1]) * 100.0)
                roi_metric_frames += 1

        dt_original = temporal_delta(prev_original_gray, gray_original)
        dt_swapped = temporal_delta(prev_swapped_gray, gray_swapped)
        if dt_original is not None and dt_swapped is not None:
            original_temporal_values.append(dt_original)
            swapped_temporal_values.append(dt_swapped)

        frame_item: Dict[str, float] = {
            "frame_index": float(index),
            "full_mse": mse,
            "full_psnr_db": full_psnr_values[-1],
            "full_ssim": full_ssim_values[-1],
            "change_ratio_percent": change_ratio,
            "face_detected_original": 1.0 if face_original is not None else 0.0,
            "face_detected_swapped": 1.0 if face_swapped is not None else 0.0,
        }
        if face_original is not None and roi_mse_values:
            frame_item["roi_mse"] = roi_mse_values[-1]
            frame_item["roi_psnr_db"] = roi_psnr_values[-1]
            frame_item["roi_ssim"] = roi_ssim_values[-1]
            frame_item["face_area_ratio_percent"] = face_area_ratio_values[-1]
        if dt_original is not None and dt_swapped is not None:
            frame_item["original_frame_delta"] = dt_original
            frame_item["swapped_frame_delta"] = dt_swapped
            frame_item["frame_delta_gap"] = abs(dt_original - dt_swapped)
        frame_series.append(frame_item)

        prev_original_gray = gray_original
        prev_swapped_gray = gray_swapped
        sampled_frames += 1
        index += 1

    original_cap.release()
    swapped_cap.release()

    temporal_gap_mean = 0.0
    if original_temporal_values and swapped_temporal_values:
        temporal_gap_mean = float(
            mean(abs(a - b) for a, b in zip(original_temporal_values, swapped_temporal_values))
        )

    summary = {
        "original_video": original_info,
        "swapped_video": swapped_info,
        "sampling": {
            "sample_step": args.sample_step,
            "sampled_frames": sampled_frames,
            "diff_threshold": args.diff_threshold,
            "resize_width": args.resize_width,
        },
        "full_frame_metrics": {
            "mse": summarize(full_mse_values),
            "psnr_db": summarize(full_psnr_values),
            "ssim": summarize(full_ssim_values),
            "change_ratio_percent": summarize(change_ratio_values),
        },
        "face_region_metrics": {
            "roi_frames": roi_metric_frames,
            "face_area_ratio_percent": summarize(face_area_ratio_values),
            "mse": summarize(roi_mse_values),
            "psnr_db": summarize(roi_psnr_values),
            "ssim": summarize(roi_ssim_values),
        },
        "face_detection": {
            "original_detected_frames": face_frames_original,
            "swapped_detected_frames": face_frames_swapped,
            "original_detection_rate_percent": float(face_frames_original / sampled_frames * 100.0) if sampled_frames else 0.0,
            "swapped_detection_rate_percent": float(face_frames_swapped / sampled_frames * 100.0) if sampled_frames else 0.0,
        },
        "temporal_metrics": {
            "original_frame_delta": summarize(original_temporal_values),
            "swapped_frame_delta": summarize(swapped_temporal_values),
            "delta_gap_mean": temporal_gap_mean,
        },
        "frame_series": frame_series,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"saved metrics to: {args.output_json}")


if __name__ == "__main__":
    main()
