"""Conversational Vision Chat Engine combining ANN intent routing and YOLOv8 detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from PIL import Image

from detector import Detection, DetectionResult, ObjectDetector, draw_detections
from intent_ann import COCO_CLASSES, IntentANNClassifier, IntentPrediction
from security import validate_user_prompt


@dataclass
class ChatTurnResponse:
    text: str
    intent_prediction: IntentPrediction
    annotated_image: Optional[Image.Image] = None
    filtered_detections: Optional[List[Detection]] = None
    detection_result: Optional[DetectionResult] = None


class VisionChatEngine:
    """Routes natural-language queries with an ANN and answers over detected objects."""

    def __init__(self, classifier: IntentANNClassifier, detector: ObjectDetector) -> None:
        self.classifier = classifier
        self.detector = detector

    def handle_message(
        self,
        prompt: str,
        active_image: Optional[Image.Image],
        cached_result: Optional[DetectionResult],
        conf_threshold: float = 0.25,
        new_image_uploaded: bool = False,
        high_recall: bool = False,
    ) -> ChatTurnResponse:
        guard = validate_user_prompt(prompt, new_image_uploaded=new_image_uploaded)
        if not guard.allowed:
            blocked_intent = IntentPrediction(
                intent="blocked_security_l2",
                confidence=1.0,
                target_classes=(),
                probabilities={"blocked_security_l2": 1.0},
            )
            return ChatTurnResponse(text=guard.message, intent_prediction=blocked_intent)

        prediction = self.classifier.predict(prompt)

        # Allow chat keywords to escalate to High-Recall tiled scan automatically
        lower_prompt = prompt.lower()
        effective_high_recall = high_recall or any(
            kw in lower_prompt
            for kw in ("deep scan", "high recall", "thorough", "small object", "every single", "carefully")
        )

        # Handle help queries even before an image is provided
        if prediction.intent == "help" and not new_image_uploaded:
            sample_classes = ", ".join(COCO_CLASSES[:18])
            reply = (
                "I am your **Local Deep Learning Vision Chatbot** powered by an **MLP ANN intent classifier** "
                "and **optimized YOLOv8n ONNX object detector**.\n\n"
                "**How to use me:**\n"
                "- Attach any image (`.jpg`, `.png`, `.webp`) in the chat bar to detect all objects automatically.\n"
                "- Choose **Fast (Single Pass)** or **High-Recall (Full + 2x2 Tiles)** in the sidebar (or type *\"deep scan\"* in chat for small/distant objects).\n"
                "- Ask follow-up questions about the current image without re-uploading:\n"
                "  - *\"Detect all objects\"* or *\"What is in this image?\"*\n"
                "  - *\"How many people are there?\"* or *\"Count the cars\"*\n"
                "  - *\"Find only dogs\"* or *\"Is there a laptop?\"*\n"
                "  - *\"What is the highest confidence detection?\"*\n"
                "  - *\"What is on the left side?\"* or *\"Show bounding boxes\"*\n"
                "  - *\"Summarize image resolution and colors\"*\n\n"
                f"**Supports all 80 COCO classes**, including: `{sample_classes}`, and more (see the sidebar list)."
            )
            return ChatTurnResponse(text=reply, intent_prediction=prediction)

        if active_image is None:
            return ChatTurnResponse(
                text=(
                    "Please **attach an image** using the paperclip button in the chat box below "
                    "(or load a demo photo from the sidebar), and I will detect all objects and answer your questions!"
                ),
                intent_prediction=prediction,
            )

        # Run YOLOv8n inference if uncached, threshold changed, or mode escalated to high_recall
        result = cached_result
        need_mode_upgrade = (
            result is not None
            and effective_high_recall
            and not result.mode_name.startswith("High-Recall")
            and max(active_image.size) > 640
        )
        need_mode_downgrade = (
            result is not None
            and not effective_high_recall
            and result.mode_name.startswith("High-Recall")
        )
        if (
            result is None
            or abs(result.conf_threshold - conf_threshold) > 1e-6
            or need_mode_upgrade
            or need_mode_downgrade
        ):
            result = self.detector.detect(
                active_image,
                conf_threshold=conf_threshold,
                high_recall=effective_high_recall,
            )

        intent = prediction.intent
        targets = prediction.target_classes
        dets = result.detections

        if intent == "detect_all" or (new_image_uploaded and not prompt.strip()):
            annotated = draw_detections(active_image, dets)
            text = self._format_detect_all(result)
            return ChatTurnResponse(
                text=text,
                intent_prediction=prediction,
                annotated_image=annotated,
                filtered_detections=dets,
                detection_result=result,
            )

        if intent == "count_objects":
            return self._handle_count(active_image, result, prediction, targets)

        if intent == "find_object":
            return self._handle_find(active_image, result, prediction, targets)

        if intent == "top_confidence":
            return self._handle_top_confidence(active_image, result, prediction)

        if intent == "spatial_info":
            return self._handle_spatial(active_image, result, prediction, prompt, targets)

        if intent == "summary_stats":
            annotated = draw_detections(active_image, dets)
            text = self._format_summary(result)
            return ChatTurnResponse(
                text=text,
                intent_prediction=prediction,
                annotated_image=annotated,
                filtered_detections=dets,
                detection_result=result,
            )

        annotated = draw_detections(active_image, dets)
        return ChatTurnResponse(
            text=self._format_detect_all(result),
            intent_prediction=prediction,
            annotated_image=annotated,
            filtered_detections=dets,
            detection_result=result,
        )

    def _format_detect_all(self, result: DetectionResult) -> str:
        dets = result.detections
        if not dets:
            return (
                f"Scanned the image (`{result.stats.width}x{result.stats.height} px`, "
                f"`{result.mode_name}`, `{result.inference_ms} ms`), "
                f"but **no objects** exceeded the `{result.conf_threshold:.0%}` confidence threshold. "
                "Try lowering the Confidence Threshold slider or switching to High-Recall mode in the sidebar."
            )

        counts_str = ", ".join(f"**{cnt} {lbl}**" for lbl, cnt in result.counts.items())
        items_lines = "\n".join(
            f"{idx}. **{d.label}** — `{d.confidence * 100:.1f}%` ({d.position}, area `{d.area_pct}%`)"
            for idx, d in enumerate(dets, start=1)
        )
        return (
            f"Detected **{len(dets)} object(s)** across **{len(result.counts)} class(es)** "
            f"using `{result.mode_name}` in `{result.inference_ms} ms`:\n\n"
            f"- **Class Totals:** {counts_str}\n"
            f"- **Image Size:** `{result.stats.width}×{result.stats.height} px` ({result.stats.dominant_tone} lighting)\n\n"
            f"**All Detected Objects:**\n{items_lines}"
        )

    def _handle_count(
        self,
        image: Image.Image,
        result: DetectionResult,
        prediction: IntentPrediction,
        targets: tuple[str, ...],
    ) -> ChatTurnResponse:
        dets = result.detections
        if targets:
            matched = [d for d in dets if d.label in targets]
            target_str = ", ".join(targets)
            if not matched:
                return ChatTurnResponse(
                    text=(
                        f"I counted **0 `{target_str}`** in the image at `{result.conf_threshold:.0%}` confidence "
                        f"(total detected objects of all classes: **{len(dets)}**)."
                    ),
                    intent_prediction=prediction,
                    filtered_detections=[],
                    detection_result=result,
                )
            annotated = draw_detections(image, matched)
            per_cls = ", ".join(f"**{sum(1 for d in matched if d.label == t)} {t}**" for t in targets)
            return ChatTurnResponse(
                text=f"Count for requested class (`{target_str}`): {per_cls} (**{len(matched)} total**).",
                intent_prediction=prediction,
                annotated_image=annotated,
                filtered_detections=matched,
                detection_result=result,
            )

        if not dets:
            return ChatTurnResponse(
                text=f"There are **0 objects** detected above `{result.conf_threshold:.0%}` confidence.",
                intent_prediction=prediction,
                filtered_detections=[],
                detection_result=result,
            )

        lines = [f"- **{lbl}:** {cnt}" for lbl, cnt in result.counts.items()]
        return ChatTurnResponse(
            text=f"Total objects detected: **{len(dets)}**\n\n" + "\n".join(lines),
            intent_prediction=prediction,
            annotated_image=draw_detections(image, dets),
            filtered_detections=dets,
            detection_result=result,
        )

    def _handle_find(
        self,
        image: Image.Image,
        result: DetectionResult,
        prediction: IntentPrediction,
        targets: tuple[str, ...],
    ) -> ChatTurnResponse:
        dets = result.detections
        if not targets:
            annotated = draw_detections(image, dets)
            return ChatTurnResponse(
                text=self._format_detect_all(result),
                intent_prediction=prediction,
                annotated_image=annotated,
                filtered_detections=dets,
                detection_result=result,
            )

        matched = [d for d in dets if d.label in targets]
        target_str = ", ".join(targets)
        if not matched:
            avail = ", ".join(result.counts.keys()) if result.counts else "none"
            return ChatTurnResponse(
                text=(
                    f"No **`{target_str}`** found at `{result.conf_threshold:.0%}` confidence.\n"
                    f"Detected classes in this image: `{avail}`."
                ),
                intent_prediction=prediction,
                filtered_detections=[],
                detection_result=result,
            )

        details = "\n".join(
            f"- `{d.label}` — **{d.confidence * 100:.1f}%** confidence at `{d.position}` (box `{list(d.bbox)}`)"
            for d in matched
        )
        return ChatTurnResponse(
            text=f"Yes! Found **{len(matched)} matching `{target_str}`**:\n\n{details}",
            intent_prediction=prediction,
            annotated_image=draw_detections(image, matched),
            filtered_detections=matched,
            detection_result=result,
        )

    def _handle_top_confidence(
        self,
        image: Image.Image,
        result: DetectionResult,
        prediction: IntentPrediction,
    ) -> ChatTurnResponse:
        dets = result.detections
        if not dets:
            return ChatTurnResponse(
                text="No objects were detected above the confidence threshold, so there is no top prediction.",
                intent_prediction=prediction,
                filtered_detections=[],
                detection_result=result,
            )

        top_n = dets[:5]
        lines = [
            f"{idx}. **{d.label}** — `{d.confidence * 100:.1f}%` ({d.position}, area `{d.area_pct}%`)"
            for idx, d in enumerate(top_n, start=1)
        ]
        annotated = draw_detections(image, [dets[0]])
        return ChatTurnResponse(
            text="**Top Confidence Predictions:**\n\n" + "\n".join(lines),
            intent_prediction=prediction,
            annotated_image=annotated,
            filtered_detections=top_n,
            detection_result=result,
        )

    def _handle_spatial(
        self,
        image: Image.Image,
        result: DetectionResult,
        prediction: IntentPrediction,
        prompt: str,
        targets: tuple[str, ...],
    ) -> ChatTurnResponse:
        dets = result.detections
        if targets:
            dets = [d for d in dets if d.label in targets]

        lower = prompt.lower()
        region_keywords = [r for r in ("left", "right", "top", "bottom", "center") if r in lower]
        if region_keywords:
            dets = [d for d in dets if any(rk in d.position for rk in region_keywords)]

        if not dets:
            return ChatTurnResponse(
                text="No detected objects matched that spatial region or filter.",
                intent_prediction=prediction,
                filtered_detections=[],
                detection_result=result,
            )

        lines = [
            f"- **{d.label}** (`{d.confidence * 100:.0f}%`): located at **{d.position}**, box `{list(d.bbox)}`, covers `{d.area_pct}%` of frame"
            for d in dets
        ]
        return ChatTurnResponse(
            text="**Spatial Layout & Bounding Boxes:**\n\n" + "\n".join(lines),
            intent_prediction=prediction,
            annotated_image=draw_detections(image, dets),
            filtered_detections=dets,
            detection_result=result,
        )

    def _format_summary(self, result: DetectionResult) -> str:
        s = result.stats
        classes = ", ".join(f"`{k}` ({v})" for k, v in result.counts.items()) if result.counts else "None"
        return (
            "**Image & Detection Summary:**\n\n"
            f"- **Resolution:** `{s.width} × {s.height} px` (aspect ratio `{s.aspect_ratio}`)\n"
            f"- **Brightness / Tone:** `{s.mean_brightness}%` average luminance (**{s.dominant_tone}**)\n"
            f"- **Detection Mode:** `{result.mode_name}` (`{result.inference_ms} ms` on CPU)\n"
            f"- **Total Objects:** `{len(result.detections)}`\n"
            f"- **Detected Classes:** {classes}"
        )
