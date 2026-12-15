"""Deep Learning Object Detection (YOLOv8n ONNX) and visual annotation helpers."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import asdict, dataclass
import io
import json
import os
from pathlib import Path
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

from intent_ann import COCO_CLASSES


# High-contrast color palette cycled deterministically by class ID
BOX_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (37, 99, 235),    # Blue
    (220, 38, 38),    # Red
    (5, 150, 105),    # Emerald
    (217, 119, 6),    # Amber
    (124, 58, 237),   # Violet
    (219, 39, 119),   # Pink
    (8, 145, 178),    # Cyan
    (77, 124, 15),    # Lime
    (234, 88, 12),    # Orange
    (79, 70, 229),    # Indigo
)


@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    area_pct: float
    position: str


@dataclass(frozen=True)
class ImageStats:
    width: int
    height: int
    mode: str
    aspect_ratio: str
    mean_brightness: float
    dominant_tone: str


@dataclass
class DetectionResult:
    detections: List[Detection]
    counts: Dict[str, int]
    stats: ImageStats
    conf_threshold: float
    inference_ms: float
    mode_name: str = "Fast (Single Pass)"


def describe_position(bbox: Sequence[int], width: int, height: int) -> str:
    """Map bounding-box center to a 3x3 spatial region label."""
    x1, y1, x2, y2 = bbox
    cx = ((x1 + x2) / 2.0) / max(width, 1)
    cy = ((y1 + y2) / 2.0) / max(height, 1)

    horiz = "left" if cx < 0.35 else ("right" if cx > 0.65 else "center")
    vert = "top" if cy < 0.35 else ("bottom" if cy > 0.65 else "middle")
    if vert == "middle" and horiz == "center":
        return "center"
    if vert == "middle":
        return f"center-{horiz}"
    if horiz == "center":
        return f"{vert}-center"
    return f"{vert}-{horiz}"


def compute_image_stats(image: Image.Image) -> ImageStats:
    """Compute resolution, aspect ratio, brightness, and dominant color tone."""
    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    r_mean, g_mean, b_mean = arr.mean(axis=(0, 1))
    brightness = float((0.299 * r_mean + 0.587 * g_mean + 0.114 * b_mean) / 255.0)

    if brightness < 0.25:
        tone = "Dark"
    elif brightness > 0.78:
        tone = "Bright"
    elif r_mean > g_mean + 18 and r_mean > b_mean + 18:
        tone = "Warm / Reddish"
    elif b_mean > r_mean + 18 and b_mean > g_mean + 12:
        tone = "Cool / Bluish"
    elif g_mean > r_mean + 15 and g_mean > b_mean + 15:
        tone = "Natural / Greenish"
    else:
        tone = "Balanced"

    w, h = rgb.size
    divisor = int(np.gcd(w, h)) if w > 0 and h > 0 else 1
    ratio = f"{w // divisor}:{h // divisor}"

    return ImageStats(
        width=w,
        height=h,
        mode=image.mode,
        aspect_ratio=ratio,
        mean_brightness=round(brightness * 100.0, 1),
        dominant_tone=tone,
    )


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_detections(
    image: Image.Image,
    detections: Sequence[Detection],
    filter_labels: Optional[Iterable[str]] = None,
) -> Image.Image:
    """Draw color-coded bounding boxes and confidence labels onto an image."""
    allowed = {lbl.lower() for lbl in filter_labels} if filter_labels else None
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)

    w, h = canvas.size
    stroke = max(2, min(w, h) // 220)
    font_size = max(13, min(w, h) // 36)
    font = _load_font(font_size)

    for det in detections:
        if allowed is not None and det.label.lower() not in allowed:
            continue

        x1, y1, x2, y2 = det.bbox
        color = BOX_PALETTE[det.class_id % len(BOX_PALETTE)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=stroke)

        caption = f"{det.label} {det.confidence * 100:.0f}%"
        text_box = draw.textbbox((0, 0), caption, font=font)
        tw = text_box[2] - text_box[0]
        th = text_box[3] - text_box[1]
        pad_x, pad_y = 6, 3

        pill_y1 = max(0, y1 - th - pad_y * 2 - 2)
        pill_y2 = pill_y1 + th + pad_y * 2
        if pill_y2 > h:
            pill_y1 = max(0, y1)
            pill_y2 = min(h, pill_y1 + th + pad_y * 2)

        pill_x1 = max(0, x1)
        pill_x2 = min(w, pill_x1 + tw + pad_x * 2)

        draw.rectangle([pill_x1, pill_y1, pill_x2, pill_y2], fill=color)
        draw.text((pill_x1 + pad_x, pill_y1 + pad_y), caption, fill=(255, 255, 255), font=font)

    return canvas


def detections_to_json(result: DetectionResult) -> str:
    """Serialize detection results and image statistics to formatted JSON."""
    payload = {
        "detection_mode": result.mode_name,
        "confidence_threshold": result.conf_threshold,
        "inference_ms": result.inference_ms,
        "total_objects": len(result.detections),
        "class_counts": result.counts,
        "image_stats": asdict(result.stats),
        "detections": [asdict(d) for d in result.detections],
    }
    return json.dumps(payload, indent=2)


def detections_to_csv(result: DetectionResult) -> str:
    """Serialize detection list to CSV format."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["index", "label", "confidence_pct", "x1", "y1", "x2", "y2", "area_pct", "position"])
    for idx, d in enumerate(result.detections, start=1):
        writer.writerow([
            idx,
            d.label,
            round(d.confidence * 100, 2),
            d.bbox[0],
            d.bbox[1],
            d.bbox[2],
            d.bbox[3],
            d.area_pct,
            d.position,
        ])
    return buf.getvalue()


def _nms_class_aware(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float = 0.45,
    ios_threshold: float | None = None,
    priority_scores: np.ndarray | None = None,
    boost_scores: bool = False,
) -> Tuple[List[int], np.ndarray]:
    """Perform class-aware Non-Maximum Suppression with optional containment check."""
    if len(boxes) == 0:
        return [], scores

    x1 = boxes[:, 0].astype(np.float32)
    y1 = boxes[:, 1].astype(np.float32)
    x2 = boxes[:, 2].astype(np.float32)
    y2 = boxes[:, 3].astype(np.float32)
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    updated_scores = scores.copy()
    rank_scores = priority_scores if priority_scores is not None else scores
    order = np.argsort(rank_scores)[::-1]
    keep: List[int] = []

    # Vehicle classes that are frequently confused on cropped half-object tiles
    vehicle_ids = {2, 5, 6, 7}  # car, bus, train, truck

    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        if order.size == 1:
            break

        rest = order[1:]
        same_class = class_ids[rest] == class_ids[idx]
        if int(class_ids[idx]) in vehicle_ids:
            compatible = np.logical_or(same_class, np.isin(class_ids[rest], list(vehicle_ids)))
        else:
            compatible = same_class

        if not np.any(compatible):
            order = rest
            continue

        cand_indices = rest[compatible]
        other_indices = rest[~compatible]

        xx1 = np.maximum(x1[idx], x1[cand_indices])
        yy1 = np.maximum(y1[idx], y1[cand_indices])
        xx2 = np.minimum(x2[idx], x2[cand_indices])
        yy2 = np.minimum(y2[idx], y2[cand_indices])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[idx] + areas[cand_indices] - inter + 1e-6
        iou = inter / union

        same_mask = class_ids[cand_indices] == class_ids[idx]
        suppressed = np.logical_and(same_mask, iou > iou_threshold)

        if ios_threshold is not None:
            min_areas = np.minimum(areas[idx], areas[cand_indices]) + 1e-6
            ios = inter / min_areas
            # Suppress same-class overlaps OR smaller cross-vehicle fragments inside a full box
            suppressed = np.logical_or(suppressed, ios > ios_threshold)

            if boost_scores:
                confirm_mask = np.logical_and(same_mask, iou >= 0.65)
                if np.any(confirm_mask):
                    best_tile_score = float(updated_scores[cand_indices[confirm_mask]].max())
                    if best_tile_score > updated_scores[idx]:
                        updated_scores[idx] = best_tile_score

        surviving = cand_indices[~suppressed]
        merged_rest = np.concatenate([other_indices, surviving])
        order = merged_rest[np.argsort(rank_scores[merged_rest])[::-1]]

    return keep, updated_scores


class ObjectDetector:
    """Runs optimized YOLOv8n ONNX object detection on CPU via ONNX Runtime."""

    INPUT_SIZE: int = 640

    def __init__(self, weights_path: Path | str = "models/yolov8n.onnx") -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"YOLOv8n ONNX model not found at {self.weights_path}")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Optimal intra-op thread count avoids HT oversubscription slowdowns on CPU
        cpu_threads = min(4, max(1, (os.cpu_count() or 4) // 2))
        opts.intra_op_num_threads = cpu_threads
        opts.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(self.weights_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _preprocess(self, rgb: Image.Image) -> Tuple[np.ndarray, float, int, int]:
        """Letterbox-resize RGB image to [1, 3, 640, 640] float32 in [0, 1]."""
        orig_w, orig_h = rgb.size
        size = self.INPUT_SIZE
        scale = min(size / max(orig_w, 1), size / max(orig_h, 1))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))

        resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
        pad_left = int(round((size - new_w) / 2.0 - 0.1))
        pad_top = int(round((size - new_h) / 2.0 - 0.1))

        canvas = Image.new("RGB", (size, size), (114, 114, 114))
        canvas.paste(resized, (pad_left, pad_top))

        arr = np.asarray(canvas, dtype=np.float32) * (1.0 / 255.0)
        blob = np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...])
        return blob, scale, pad_left, pad_top

    def _infer_region(
        self,
        region: Image.Image,
        conf_threshold: float,
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run YOLOv8n on one image/tile and map predictions back to full-image coords."""
        rw, rh = region.size
        blob, scale, pad_left, pad_top = self._preprocess(region)
        raw_output = self.session.run([self.output_name], {self.input_name: blob})[0]

        # Output shape: [1, 84, 8400] -> [8400, 84]
        preds = raw_output[0].T
        class_scores = preds[:, 4:]
        max_scores = class_scores.max(axis=1)
        mask = max_scores >= conf_threshold

        if not np.any(mask):
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )

        filtered_preds = preds[mask]
        filtered_scores_mat = class_scores[mask]
        class_ids = np.argmax(filtered_scores_mat, axis=1)
        scores = filtered_scores_mat[np.arange(filtered_preds.shape[0]), class_ids]

        cx = filtered_preds[:, 0]
        cy = filtered_preds[:, 1]
        bw = filtered_preds[:, 2]
        bh = filtered_preds[:, 3]

        x1 = np.clip((cx - bw * 0.5 - pad_left) / scale, 0, rw) + offset_x
        y1 = np.clip((cy - bh * 0.5 - pad_top) / scale, 0, rh) + offset_y
        x2 = np.clip((cx + bw * 0.5 - pad_left) / scale, 0, rw) + offset_x
        y2 = np.clip((cy + bh * 0.5 - pad_top) / scale, 0, rh) + offset_y
        boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)

        return boxes, scores.astype(np.float32), class_ids.astype(np.int64)

    def _build_tiles(self, rgb: Image.Image, overlap: float = 0.16) -> List[Tuple[int, int, int, int, Image.Image]]:
        """Create 2x2 overlapping tiles for multi-scale detection of small objects."""
        w, h = rgb.size
        half_w = int(round(w * (0.5 + overlap * 0.5)))
        half_h = int(round(h * (0.5 + overlap * 0.5)))
        x_right = max(0, w - half_w)
        y_bottom = max(0, h - half_h)

        coords = [
            (0, 0, half_w, half_h),
            (x_right, 0, w, half_h),
            (0, y_bottom, half_w, h),
            (x_right, y_bottom, w, h),
        ]
        return [(tx1, ty1, tx2, ty2, rgb.crop((tx1, ty1, tx2, ty2))) for tx1, ty1, tx2, ty2 in coords]

    def detect(
        self,
        image: Image.Image,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        high_recall: bool = False,
    ) -> DetectionResult:
        """Run fast single-pass or high-recall multi-scale tiled detection."""
        rgb = image.convert("RGB")
        w, h = rgb.size
        img_area = max(w * h, 1)
        stats = compute_image_stats(rgb)

        start = time.perf_counter()

        boxes_list: List[np.ndarray] = []
        scores_list: List[np.ndarray] = []
        cls_list: List[np.ndarray] = []
        priority_list: List[np.ndarray] = []

        # Pass 1: Full-frame detection (always prioritized over cropped tile boxes)
        f_boxes, f_scores, f_cls = self._infer_region(rgb, conf_threshold)
        if len(f_boxes) > 0:
            boxes_list.append(f_boxes)
            scores_list.append(f_scores)
            cls_list.append(f_cls)
            priority_list.append(f_scores + 1.0)

        use_tiling = high_recall and max(w, h) > self.INPUT_SIZE
        mode_name = "High-Recall (Full + 2x2 Tiles)" if use_tiling else "Fast (Single Pass)"

        if use_tiling:
            margin = 8.0
            for tx1, ty1, tx2, ty2, tile in self._build_tiles(rgb):
                t_boxes, t_scores, t_cls = self._infer_region(tile, conf_threshold, tx1, ty1)
                if len(t_boxes) == 0:
                    continue

                # Filter out large detections truncated against an interior tile split edge
                tile_area = max((tx2 - tx1) * (ty2 - ty1), 1)
                box_areas = (t_boxes[:, 2] - t_boxes[:, 0]) * (t_boxes[:, 3] - t_boxes[:, 1])
                touches_cut = (
                    ((tx1 > 0) & (t_boxes[:, 0] <= tx1 + margin))
                    | ((ty1 > 0) & (t_boxes[:, 1] <= ty1 + margin))
                    | ((tx2 < w) & (t_boxes[:, 2] >= tx2 - margin))
                    | ((ty2 < h) & (t_boxes[:, 3] >= ty2 - margin))
                )
                valid_tile = ~((touches_cut) & (box_areas > 0.12 * tile_area))
                if not np.any(valid_tile):
                    continue

                boxes_list.append(t_boxes[valid_tile])
                scores_list.append(t_scores[valid_tile])
                cls_list.append(t_cls[valid_tile])
                priority_list.append(t_scores[valid_tile])

        detections: List[Detection] = []
        if boxes_list:
            all_boxes = np.concatenate(boxes_list, axis=0)
            all_scores = np.concatenate(scores_list, axis=0)
            all_cls = np.concatenate(cls_list, axis=0)
            all_prio = np.concatenate(priority_list, axis=0)

            keep_indices, final_scores = _nms_class_aware(
                all_boxes,
                all_scores,
                all_cls,
                iou_threshold=iou_threshold,
                ios_threshold=0.72 if use_tiling else None,
                priority_scores=all_prio,
                boost_scores=use_tiling,
            )
            for idx in keep_indices:
                cls_id = int(all_cls[idx])
                conf = float(final_scores[idx])
                bx1, by1, bx2, by2 = [int(round(v)) for v in all_boxes[idx]]
                bx1 = max(0, min(bx1, w))
                by1 = max(0, min(by1, h))
                bx2 = max(0, min(bx2, w))
                by2 = max(0, min(by2, h))
                area_pct = round(((max(0, bx2 - bx1) * max(0, by2 - by1)) / img_area) * 100.0, 2)
                label = COCO_CLASSES[cls_id] if 0 <= cls_id < len(COCO_CLASSES) else f"class_{cls_id}"
                detections.append(
                    Detection(
                        class_id=cls_id,
                        label=label,
                        confidence=round(conf, 4),
                        bbox=(bx1, by1, bx2, by2),
                        area_pct=area_pct,
                        position=describe_position((bx1, by1, bx2, by2), w, h),
                    )
                )

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 1)
        detections.sort(key=lambda d: d.confidence, reverse=True)
        counts = dict(Counter(d.label for d in detections))

        return DetectionResult(
            detections=detections,
            counts=counts,
            stats=stats,
            conf_threshold=conf_threshold,
            inference_ms=elapsed_ms,
            mode_name=mode_name,
        )
