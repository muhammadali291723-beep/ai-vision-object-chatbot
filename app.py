"""Interactive Streamlit UI for the AI Vision Object Detection Chatbot."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image
import streamlit as st

from chat_engine import ChatTurnResponse, VisionChatEngine
from detector import (
    Detection,
    DetectionResult,
    ObjectDetector,
    detections_to_csv,
    detections_to_json,
    draw_detections,
)
from intent_ann import COCO_CLASSES, IntentANNClassifier
from security import (
    IPRateTracker,
    RATE_LIMIT_MAX_IMAGES,
    SUGGESTED_IMAGE_QUESTIONS,
    extract_client_ip,
    format_wait_time,
    validate_image_bytes,
    validate_user_prompt,
)


PROJECT_DIR = Path(__file__).resolve().parent
ANN_MODEL_PATH = PROJECT_DIR / "models" / "intent_ann.joblib"
YOLO_MODEL_PATH = PROJECT_DIR / "models" / "yolov8n.onnx"
SAMPLES_DIR = PROJECT_DIR / "samples"


st.set_page_config(
    page_title="AI Vision Object Chatbot",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_theme_and_animations() -> None:
    """Apply sleek black & grey high-contrast palette and smooth CSS animations."""
    st.markdown(
        """
        <style>
        /* High-contrast obsidian black & charcoal background */
        .stApp {
            background: linear-gradient(180deg, #09090B 0%, #141418 100%);
            color: #F4F4F5;
        }

        [data-testid="stSidebar"] {
            background-color: #111114;
            border-right: 1.5px solid #3F3F46;
        }
        [data-testid="stSidebar"] * {
            color: #F4F4F5;
        }

        /* Smooth Animations */
        @keyframes heroGradient {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }
        @keyframes pulseDot {
            0%, 100% { transform: scale(1); opacity: 1; box-shadow: 0 0 0 0 rgba(228, 228, 231, 0.7); }
            50% { transform: scale(1.25); opacity: 0.9; box-shadow: 0 0 0 8px rgba(228, 228, 231, 0); }
        }
        @keyframes borderGlow {
            0%, 100% { border-color: #52525B; box-shadow: 0 10px 26px rgba(0, 0, 0, 0.65); }
            50% { border-color: #A1A1AA; box-shadow: 0 12px 30px rgba(161, 161, 170, 0.16); }
        }
        @keyframes chatSlideUp {
            from { opacity: 0; transform: translateY(14px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @keyframes imgReveal {
            from { opacity: 0; transform: scale(0.96); }
            to { opacity: 1; transform: scale(1); }
        }

        /* Animated Black & Grey Metallic Hero Header */
        .hero-card {
            background: linear-gradient(120deg, #09090B, #27272A, #3F3F46, #18181B, #09090B);
            background-size: 260% 260%;
            animation: heroGradient 8s ease infinite, borderGlow 5s ease-in-out infinite;
            color: #FFFFFF;
            padding: 1.3rem 1.55rem;
            border-radius: 16px;
            margin-bottom: 1rem;
            border: 1.5px solid #52525B;
        }
        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid #71717A;
            padding: 3px 11px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.4px;
            color: #E4E4E7;
            margin-bottom: 0.5rem;
        }
        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #E4E4E7;
            display: inline-block;
            animation: pulseDot 2s infinite;
        }
        .hero-title {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 800;
            color: #FFFFFF;
            line-height: 1.2;
        }
        .hero-sub {
            margin: 0.35rem 0 0 0;
            font-size: 0.94rem;
            color: #D4D4D8;
        }

        /* High-Contrast Charcoal Metric Cards */
        [data-testid="stMetric"] {
            background: #16161B;
            border: 1.5px solid #3F3F46;
            border-radius: 14px;
            padding: 0.75rem 1rem;
            box-shadow: 0 6px 16px rgba(0, 0, 0, 0.45);
            transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
            animation: chatSlideUp 0.35s ease-out;
        }
        [data-testid="stMetric"]:hover {
            transform: translateY(-3px);
            box-shadow: 0 10px 22px rgba(161, 161, 170, 0.14);
            border-color: #D4D4D8;
        }
        [data-testid="stMetricLabel"] {
            color: #A1A1AA !important;
            font-weight: 700 !important;
        }
        [data-testid="stMetricValue"] {
            color: #FFFFFF !important;
            font-weight: 800 !important;
        }

        /* Sleek Black & Grey Chat Messages */
        [data-testid="stChatMessage"] {
            background: #16161B;
            border: 1.5px solid #2E2E36;
            border-left: 5px solid #A1A1AA;
            border-radius: 14px;
            padding: 0.95rem 1.15rem;
            margin-bottom: 0.8rem;
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.45);
            animation: chatSlideUp 0.34s ease-out;
        }
        [data-testid="stChatMessage"] p,
        [data-testid="stChatMessage"] li,
        [data-testid="stChatMessage"] strong {
            color: #F4F4F5;
        }
        [data-testid="stChatMessage"] code {
            background: #27272A;
            color: #E4E4E7;
            border: 1px solid #3F3F46;
        }

        /* Smooth Image Reveal & Monochrome Frame */
        [data-testid="stImage"] img {
            border-radius: 12px;
            border: 1.5px solid #52525B;
            box-shadow: 0 10px 26px rgba(0, 0, 0, 0.6);
            animation: imgReveal 0.42s ease-out;
            transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        }
        [data-testid="stImage"] img:hover {
            transform: scale(1.01);
            border-color: #D4D4D8;
            box-shadow: 0 14px 30px rgba(161, 161, 170, 0.16);
        }

        /* High-Contrast Monochrome Buttons */
        [data-testid="stButton"] button,
        [data-testid="stDownloadButton"] button {
            background: #1C1C22;
            color: #F4F4F5;
            border: 1.5px solid #71717A;
            border-radius: 10px;
            font-weight: 600;
            transition: transform 0.16s ease, background-color 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
        }
        [data-testid="stButton"] button:hover,
        [data-testid="stDownloadButton"] button:hover {
            background: #27272A;
            color: #FFFFFF;
            border-color: #E4E4E7;
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(0, 0, 0, 0.55);
        }

        /* Expanders & DataFrames */
        [data-testid="stExpander"] {
            background: #141418;
            border: 1px solid #3F3F46;
            border-radius: 10px;
        }

        /* High-Contrast Black/Grey Chat Input */
        [data-testid="stChatInput"] > div {
            border: 2px solid #71717A !important;
            border-radius: 14px !important;
            background: #141418 !important;
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.55);
            transition: border-color 0.2s ease;
        }
        [data-testid="stChatInput"] > div:focus-within {
            border-color: #E4E4E7 !important;
        }
        [data-testid="stChatInput"] textarea {
            color: #F4F4F5 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading ANN Intent Classifier...")
def get_classifier() -> IntentANNClassifier:
    return IntentANNClassifier(model_path=ANN_MODEL_PATH)


@st.cache_resource(show_spinner="Loading YOLOv8n ONNX Object Detector (CPU)...")
def get_detector() -> ObjectDetector:
    return ObjectDetector(weights_path=YOLO_MODEL_PATH)


@st.cache_resource
def get_ip_tracker() -> IPRateTracker:
    return IPRateTracker()


def _get_client_ip() -> str:
    ctx = getattr(st, "context", None)
    headers = getattr(ctx, "headers", None) if ctx is not None else None
    direct_ip = getattr(ctx, "ip_address", None) if ctx is not None else None
    return extract_client_ip(headers=headers, direct_ip=direct_ip)


def _discover_samples() -> Dict[str, Path]:
    """Discover local sample images bundled under samples/."""
    found: Dict[str, Path] = {}
    if SAMPLES_DIR.exists():
        for p in sorted(SAMPLES_DIR.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                found[p.stem.replace("_", " ").title()] = p
    return found


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "text": (
                    "Hello! I am your **AI Vision Object Detection Chatbot**.\n\n"
                    "Attach an image using the chat bar below (or pick a demo image in the sidebar) "
                    "and ask me to **detect all objects**, **count specific items**, **find objects**, "
                    "**check spatial locations**, or **summarize image stats**."
                ),
                "image": None,
                "detections": None,
                "intent": None,
            }
        ]
    if "active_image" not in st.session_state:
        st.session_state.active_image = None
    if "active_result" not in st.session_state:
        st.session_state.active_result = None
    if "last_intent" not in st.session_state:
        st.session_state.last_intent = None
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def _render_detections_table(detections: List[Detection]) -> None:
    if not detections:
        return
    rows = [
        {
            "#": idx,
            "Object Label": d.label,
            "Confidence": f"{d.confidence * 100:.1f}%",
            "Position": d.position,
            "Box [x1, y1, x2, y2]": f"[{d.bbox[0]}, {d.bbox[1]}, {d.bbox[2]}, {d.bbox[3]}]",
            "Area %": f"{d.area_pct:.2f}%",
        }
        for idx, d in enumerate(detections, start=1)
    ]
    st.dataframe(rows, width="stretch", hide_index=True)


def _append_blocked_turn(prompt_text: str, error_msg: str, level: int) -> None:
    user_display = prompt_text.strip() if prompt_text.strip() else "Image upload attempt"
    st.session_state.messages.append(
        {
            "role": "user",
            "text": user_display,
            "image": None,
            "detections": None,
            "intent": None,
        }
    )
    st.session_state.messages.append(
        {
            "role": "assistant",
            "text": f"🔒 **Security Level {level}:** {error_msg}",
            "image": None,
            "detections": None,
            "intent": None,
        }
    )


def _process_turn(
    engine: VisionChatEngine,
    ip_tracker: IPRateTracker,
    client_ip: str,
    prompt_text: str,
    uploaded_image: Image.Image | None,
    conf_threshold: float,
    high_recall: bool,
) -> None:
    new_image = uploaded_image is not None

    # Level 2 guard before consuming any image quota or running models
    guard = validate_user_prompt(prompt_text, new_image_uploaded=new_image)
    if not guard.allowed:
        _append_blocked_turn(prompt_text, guard.message, level=guard.level)
        return

    # Level 3 guard: enforce 10 images per 20 minutes per IP on every new image
    if new_image:
        allowed_ip, rate_status = ip_tracker.consume_image(client_ip)
        if not allowed_ip:
            wait_str = format_wait_time(rate_status.reset_seconds)
            limit_msg = (
                f"Sorry, I can't help you right now — IP limit reached "
                f"(**{rate_status.limit} images per 20 minutes** for IP `{rate_status.ip}`). "
                f"Please wait **{wait_str}** before uploading another image."
            )
            _append_blocked_turn(prompt_text, limit_msg, level=3)
            return

    user_display = prompt_text.strip() if prompt_text.strip() else "Detect all objects in this image"

    if uploaded_image is not None:
        st.session_state.active_image = uploaded_image
        st.session_state.active_result = None

    st.session_state.messages.append(
        {
            "role": "user",
            "text": user_display,
            "image": uploaded_image,
            "detections": None,
            "intent": None,
        }
    )

    with st.spinner("Analyzing image with YOLOv8n & MLP ANN..."):
        response: ChatTurnResponse = engine.handle_message(
            prompt=prompt_text,
            active_image=st.session_state.active_image,
            cached_result=st.session_state.active_result,
            conf_threshold=conf_threshold,
            new_image_uploaded=new_image,
            high_recall=high_recall,
        )

    if response.detection_result is not None:
        st.session_state.active_result = response.detection_result
    st.session_state.last_intent = response.intent_prediction

    st.session_state.messages.append(
        {
            "role": "assistant",
            "text": response.text,
            "image": response.annotated_image,
            "detections": response.filtered_detections,
            "intent": response.intent_prediction,
        }
    )


def main() -> None:
    _init_session_state()
    _inject_theme_and_animations()
    classifier = get_classifier()
    detector = get_detector()
    engine = VisionChatEngine(classifier=classifier, detector=detector)
    ip_tracker = get_ip_tracker()
    client_ip = _get_client_ip()
    rate_status = ip_tracker.get_status(client_ip)

    # --- Sidebar Controls & Model Diagnostics ---
    with st.sidebar:
        st.title("Controls & Models")
        mode_choice = st.radio(
            "Detection Mode",
            options=["High-Recall (Full + 2x2 Tiles)", "Fast (Single Pass)"],
            index=0,
            help="High-Recall adds 2x2 overlapping tiles to catch small/distant objects accurately.",
        )
        high_recall = mode_choice.startswith("High-Recall")

        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.22,
            step=0.02,
            help="Lower values catch more subtle/small objects; higher values keep only high-certainty boxes.",
        )

        st.subheader("Try a Sample Image")
        samples = _discover_samples()
        if samples:
            chosen_sample = st.selectbox("Select Demo Image", list(samples.keys()))
            if st.button("Load & Detect Sample", width="stretch"):
                raw_sample = samples[chosen_sample].read_bytes()
                ok_img, sample_img, err_msg = validate_image_bytes(raw_sample, samples[chosen_sample].name)
                if not ok_img or sample_img is None:
                    _append_blocked_turn("Detect all objects in sample", err_msg, level=1)
                else:
                    _process_turn(
                        engine,
                        ip_tracker,
                        client_ip,
                        "Detect all objects in this image",
                        sample_img,
                        conf_threshold,
                        high_recall,
                    )
                st.rerun()
        else:
            st.caption("Upload any image directly in the chat bar below.")

        st.divider()
        st.subheader("Security Levels (L1–L3)")
        st.caption("**Level 1 (File):** Valid images only (`<= 10 MB`, pixel guard)")
        st.caption("**Level 2 (Prompt):** Image-only questions (anti-crack active)")
        st.caption(f"**Level 3 (IP):** `{rate_status.used} / {RATE_LIMIT_MAX_IMAGES}` images in `20 min`")
        st.markdown(f"**Tracked IP:** `{client_ip}` (`{rate_status.remaining}` left)")
        if rate_status.used > 0 and rate_status.reset_seconds > 0:
            st.caption(f"Window resets in `{format_wait_time(rate_status.reset_seconds)}`")

        st.divider()
        st.subheader("ANN Intent Classifier")
        if classifier.metrics:
            m = classifier.metrics
            st.caption(
                f"MLP ANN (`{m.vocab_size}` -> `64` -> `32` -> `7`, {m.epochs} epochs) | "
                f"Train Acc: `{m.train_accuracy * 100:.1f}%` | Loss: `{m.final_loss}`"
            )
        if st.session_state.last_intent:
            li = st.session_state.last_intent
            st.markdown(f"**Last Intent:** `{li.intent}` (`{li.confidence * 100:.1f}%`)")
            if li.target_classes:
                st.markdown(f"**Target Classes:** `{', '.join(li.target_classes)}`")

        active_res: DetectionResult | None = st.session_state.active_result
        active_img: Image.Image | None = st.session_state.active_image
        if active_res and active_img:
            st.divider()
            st.subheader("Export Results")
            annotated_full = draw_detections(active_img, active_res.detections)
            png_buf = io.BytesIO()
            annotated_full.save(png_buf, format="PNG")

            st.download_button(
                "Download Annotated PNG",
                data=png_buf.getvalue(),
                file_name="detected_objects.png",
                mime="image/png",
                width="stretch",
            )
            st.download_button(
                "Download JSON Report",
                data=detections_to_json(active_res),
                file_name="detections.json",
                mime="application/json",
                width="stretch",
            )
            st.download_button(
                "Download CSV Table",
                data=detections_to_csv(active_res),
                file_name="detections.csv",
                mime="text/csv",
                width="stretch",
            )

        st.divider()
        with st.expander("Supported Object Classes (80 COCO)"):
            st.write(", ".join(COCO_CLASSES))

        if st.button("Clear Chat & Reset", width="stretch"):
            st.session_state.clear()
            st.rerun()

    # --- Main Header ---
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-badge"><span class="status-dot"></span> AI Vision Ready &bull; Security Levels 1&ndash;3 Active</div>
            <h1 class="hero-title">AI Vision Object Detection Chatbot</h1>
            <p class="hero-sub">
                Multi-Scale YOLOv8n ONNX Object Detector + MLP ANN Intent Router &mdash; Image-Only Guard &amp; IP Quota ({rate_status.remaining}/{RATE_LIMIT_MAX_IMAGES} left)
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.active_result:
        res: DetectionResult = st.session_state.active_result
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Detected Objects", len(res.detections))
        c2.metric("Unique Classes", len(res.counts))
        c3.metric("Resolution", f"{res.stats.width}x{res.stats.height}")
        c4.metric("CPU Inference", f"{res.inference_ms} ms")

    # --- Chat History ---
    last_idx = len(st.session_state.messages) - 1
    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["text"])
            if msg.get("image") is not None:
                caption = "Uploaded Image" if msg["role"] == "user" else "Detected Objects (YOLOv8n)"
                st.image(msg["image"], caption=caption, width="stretch")
            if msg.get("detections"):
                with st.expander(
                    f"Detection Details ({len(msg['detections'])} object(s))",
                    expanded=(idx == last_idx),
                ):
                    _render_detections_table(msg["detections"])

    # --- Suggested Image-Related Questions (Always Available) ---
    st.markdown("**Suggested Image Questions:**")
    q_cols = st.columns(len(SUGGESTED_IMAGE_QUESTIONS))
    for col, qp in zip(q_cols, SUGGESTED_IMAGE_QUESTIONS):
        if col.button(qp, width="stretch"):
            st.session_state.pending_prompt = qp
            st.rerun()

    if st.session_state.pending_prompt:
        pending = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        _process_turn(engine, ip_tracker, client_ip, pending, None, conf_threshold, high_recall)
        st.rerun()

    # --- Unified Multimodal Chat Input ---
    submission: Any = st.chat_input(
        "Attach an image and pick or type an image question (max 10 images / 20 min)...",
        accept_file=True,
        file_type=["png", "jpg", "jpeg", "webp", "bmp"],
    )

    if submission:
        prompt_text = getattr(submission, "text", "") or ""
        files = getattr(submission, "files", None) or []
        if files:
            raw_bytes = files[0].getvalue()
            filename = getattr(files[0], "name", "")
            ok_img, uploaded_img, err_msg = validate_image_bytes(raw_bytes, filename)
            if not ok_img or uploaded_img is None:
                _append_blocked_turn(prompt_text, err_msg, level=1)
                st.rerun()
            _process_turn(engine, ip_tracker, client_ip, prompt_text, uploaded_img, conf_threshold, high_recall)
        else:
            _process_turn(engine, ip_tracker, client_ip, prompt_text, None, conf_threshold, high_recall)
        st.rerun()


if __name__ == "__main__":
    main()
