#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Video face replacement experiment based on InsightFace.

Input:
- one source face image, for example ../4_实验结果展示/目标人脸/target_face.jpg
- one target video, for example ../4_实验结果展示/原视频/source_video.mp4

Output:
- swapped video when an InsightFace swapper model is provided
- detection preview video when the swapper model is missing

The preview mode is intentional: it lets you verify that OpenCV, InsightFace,
the source face and the target video are all prepared correctly before running
the heavier face-swapping model.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import cv2
import insightface
import numpy as np
from insightface.app import FaceAnalysis
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_FACE = PROJECT_ROOT / "4_实验结果展示" / "目标人脸" / "target_face.jpg"
DEFAULT_TARGET_VIDEO = PROJECT_ROOT / "4_实验结果展示" / "原视频" / "source_video.mp4"
DEFAULT_OUTPUT_VIDEO = PROJECT_ROOT / "4_实验结果展示" / "换脸结果视频" / "swapped_result.mp4"
DEFAULT_INSIGHTFACE_ROOT = PROJECT_ROOT / ".insightface"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="InsightFace video face replacement demo")
    parser.add_argument("--source-face", type=Path, default=DEFAULT_SOURCE_FACE, help="source identity image")
    parser.add_argument("--target-video", type=Path, default=DEFAULT_TARGET_VIDEO, help="target video")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_VIDEO, help="output video")
    parser.add_argument("--swapper-model", type=Path, default=None, help="path to inswapper_128.onnx")
    parser.add_argument(
        "--insightface-root",
        type=Path,
        default=DEFAULT_INSIGHTFACE_ROOT,
        help="model cache directory (avoid using C:\\Users\\... when permission is restricted)",
    )
    parser.add_argument(
        "--buffalo-zip",
        type=Path,
        default=None,
        help="local path to buffalo_l.zip (offline setup). Will be unzipped into insightface-root/models/",
    )
    parser.add_argument("--det-size", type=int, default=640, help="face detection size")
    parser.add_argument("--max-frames", type=int, default=0, help="limit processed frames; 0 means all")
    parser.add_argument("--use-gpu", action="store_true", help="use CUDAExecutionProvider when available")
    return parser.parse_args()

def imread_unicode(path: Path, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """
    cv2.imread may fail on Windows when the path contains non-ASCII characters.
    This workaround reads bytes via numpy and decodes with OpenCV.
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except Exception:
        return None
    if data.size == 0:
        return None
    image = cv2.imdecode(data, flags)
    return image


def read_image(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"source face image not found: {path}")
    # On Windows, cv2.imread may fail when the path contains non-ASCII characters.
    # Prefer the unicode-safe loader first.
    image = imread_unicode(path, cv2.IMREAD_COLOR)
    if image is None:
        image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"cannot read source face image: {path}")
    return image


def open_video(path: Path) -> cv2.VideoCapture:
    if not path.exists():
        # Common classroom setup: user drops a video into the folder but doesn't rename it
        # to match the default `source_video.mp4`. If that happens, auto-pick the only
        # video file in the same directory to reduce friction.
        parent = path.parent
        if parent.exists() and parent.is_dir():
            candidates = []
            for ext in (".mp4", ".avi", ".mov", ".mkv"):
                candidates.extend(sorted(parent.glob(f"*{ext}")))
            if len(candidates) == 1:
                path = candidates[0]
            elif len(candidates) > 1:
                names = ", ".join(p.name for p in candidates[:10])
                raise FileNotFoundError(
                    f"target video not found: {path}. Found multiple videos in {parent}: {names}. "
                    "Please pass --target-video with the exact filename."
                )
        if not path.exists():
            raise FileNotFoundError(f"target video not found: {path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open target video: {path}")
    return capture


def _safe_extract_zip(zipf: zipfile.ZipFile, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    for member in zipf.infolist():
        name = member.filename
        # Skip directory entries
        if name.endswith("/"):
            continue
        target_path = (dest_dir / name).resolve()
        if dest_root not in target_path.parents and target_path != dest_root:
            raise RuntimeError(f"Unsafe path in zip: {name}")
    zipf.extractall(str(dest_dir))


def ensure_buffalo_l_available(insightface_root: Path, buffalo_zip: Optional[Path]) -> None:
    """
    Ensure InsightFace model pack 'buffalo_l' exists under insightface_root/models/buffalo_l.
    If python cannot access the internet, provide --buffalo-zip pointing to a local buffalo_l.zip.
    """
    model_dir = insightface_root / "models" / "buffalo_l"
    if model_dir.exists():
        return
    if buffalo_zip is None:
        default_zip = PROJECT_ROOT / "buffalo_l.zip"
        cached_zip = insightface_root / "models" / "buffalo_l.zip"
        if default_zip.exists():
            buffalo_zip = default_zip
        elif cached_zip.exists():
            buffalo_zip = cached_zip
        else:
            return
    if not buffalo_zip.exists():
        raise FileNotFoundError(f"buffalo zip not found: {buffalo_zip}")

    insightface_root.mkdir(parents=True, exist_ok=True)
    (insightface_root / "models").mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(str(buffalo_zip), "r") as zipf:
        # If zip contains top-level folder 'buffalo_l/...', extract to models/
        names = [n for n in zipf.namelist() if n and not n.endswith("/")]
        top = None
        if names:
            top = names[0].split("/", 1)[0]
        if top == "buffalo_l":
            _safe_extract_zip(zipf, insightface_root / "models")
        else:
            _safe_extract_zip(zipf, model_dir)


def build_face_analyser(use_gpu: bool, det_size: int, insightface_root: Path) -> FaceAnalysis:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
    insightface_root.mkdir(parents=True, exist_ok=True)
    app = FaceAnalysis(name="buffalo_l", root=str(insightface_root), providers=providers)
    ctx_id = 0 if use_gpu else -1
    app.prepare(ctx_id=ctx_id, det_size=(det_size, det_size))
    return app


def load_swapper(model_path: Optional[Path], use_gpu: bool):
    if model_path is None:
        return None
    if not model_path.exists():
        raise FileNotFoundError(f"swapper model not found: {model_path}")
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
    return insightface.model_zoo.get_model(str(model_path), providers=providers)


def draw_detection_preview(frame: np.ndarray, faces) -> np.ndarray:
    preview = frame.copy()
    for face in faces:
        x1, y1, x2, y2 = face.bbox.astype(int)
        cv2.rectangle(preview, (x1, y1), (x2, y2), (40, 220, 40), 2)
        cv2.putText(
            preview,
            "detected face",
            (x1, max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (40, 220, 40),
            2,
            cv2.LINE_AA,
        )
    return preview


def choose_largest_face(faces):
    return max(faces, key=lambda face: (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))


def process_video(args: argparse.Namespace) -> None:
    source_image = read_image(args.source_face)
    capture = open_video(args.target_video)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    ensure_buffalo_l_available(args.insightface_root, args.buffalo_zip)
    analyser = build_face_analyser(args.use_gpu, args.det_size, args.insightface_root)
    source_faces = analyser.get(source_image)
    if not source_faces:
        raise RuntimeError("no face detected in source face image")
    source_face = choose_largest_face(source_faces)
    swapper = load_swapper(args.swapper_model, args.use_gpu)

    fps = capture.get(cv2.CAP_PROP_FPS) or 25
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    processed = 0
    swapped = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if args.max_frames and processed >= args.max_frames:
            break

        target_faces = analyser.get(frame)
        if target_faces:
            target_face = choose_largest_face(target_faces)
            if swapper is None:
                result = draw_detection_preview(frame, target_faces)
            else:
                result = swapper.get(frame, target_face, source_face, paste_back=True)
                swapped += 1
        else:
            result = frame

        writer.write(result)
        processed += 1
        if processed % 20 == 0:
            print(f"processed {processed}/{total_frames or '?'} frames, swapped {swapped} frames")

    capture.release()
    writer.release()
    mode = "face swap" if swapper is not None else "detection preview"
    print(f"Finished {mode}.")
    print(f"Processed frames: {processed}")
    print(f"Output video: {args.output}")
    if swapper is None:
        print("Tip: provide --swapper-model path/to/inswapper_128.onnx to generate the real swapped video.")


def main() -> None:
    args = parse_args()
    process_video(args)


if __name__ == "__main__":
    main()
