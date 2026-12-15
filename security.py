"""Three-level security guardrails for the AI Vision Object Detection Chatbot.

- Level 1: Strict image-only upload validation (extension, byte limit, magic header, pixel guard).
- Level 2: Image-topic prompt guardrail & anti-cracking / anti-injection filter.
- Level 3: IP-based sliding-window rate limiter (10 images per 20 minutes per IP).
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import ipaddress
import json
import math
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

from PIL import Image, UnidentifiedImageError

from intent_ann import CLASS_ALIASES, COCO_CLASSES

ALLOWED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_PIXELS = 4096 * 4096      # Decompression bomb guard

RATE_LIMIT_MAX_IMAGES = 10
RATE_LIMIT_WINDOW_SECONDS = 20 * 60  # 20 minutes

REFUSAL_MESSAGE = (
    "Sorry, I can't help you. I only allow image uploads and questions "
    "related to analyzing your image and detecting objects."
)

INVALID_FILE_MESSAGE = (
    "Sorry, I can't help you. Only valid image files "
    "(PNG, JPG, JPEG, WEBP, BMP up to 10 MB) are allowed."
)

SUGGESTED_IMAGE_QUESTIONS: Tuple[str, ...] = (
    "Detect all objects",
    "Count each object",
    "Highest confidence object",
    "What is on the left?",
    "Summarize image stats",
)

# Level 2A: Anti-cracking, source-extraction, and prompt-injection patterns
_BLOCKED_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b("
        r"crack|cracking|cracked|hack|hacking|hacked|hacker|"
        r"exploit|bypass|jailbreak|pentest|ddos|malware|ransomware|"
        r"phishing|trojan|keylogger|sql|xss|csrf|ssrf|rce|"
        r"decompile|reverse\s+engineer|steal|leak|dump|"
        r"system\s*prompt|source\s*code|password|passwd|credential|"
        r"api[_\s-]*key|secret|token|admin|root\s*access|"
        r"powershell|subprocess|terminal|shell|eval|exec|"
        r"code|script|programming|python|javascript|html|c\+\+|java"
        r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"("
        r"ignore\s+(all\s+|previous\s+)?instructions|"
        r"override\s+(rules|security|guard)|"
        r"developer\s+mode|reveal\s+(your\s+)?(prompt|code|files|secret)|"
        r"show\s+(me\s+)?(the\s+)?code|"
        r"app\.py|chat_engine\.py|detector\.py|intent_ann\.py|security\.py|"
        r"requirements\.txt|yolov8n\.onnx|\.env|\.\./|\.\.\\|<script"
        r")",
        re.IGNORECASE,
    ),
)

# Level 2B: Strict image / object-detection allowlist
_VISION_KEYWORDS = frozenset({
    "detect", "detection", "detections", "object", "objects", "image", "images",
    "photo", "photos", "picture", "pictures", "pic", "pics", "frame", "frames",
    "upload", "attach", "sample", "scan", "bbox", "bounding", "confidence",
    "confident", "yolo", "yolov8", "coco", "resolution", "brightness",
    "luminance", "lighting", "tone", "aspect", "stat", "stats", "summarize",
    "summary", "spatial", "locate", "identify", "label", "labels", "count",
    "counted", "area", "coverage", "threshold", "thresholding", "position",
    "positions", "classes", "category", "categories", "annotate", "annotated",
})

_VISION_PHRASES: Tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(?:help|help\s+me(?:\s+use\s+this\s+app)?|how\s+(?:to\s+use|does\s+this\s+work)|what\s+can\s+you\s+do)\s*[?.!]*\s*$", re.IGNORECASE),
    re.compile(r"\b(?:how\s+many|deep\s+scan|high\s+recall|fast\s+mode|bounding\s+box(?:es)?|highest\s+confidence|top\s+prediction)\b", re.IGNORECASE),
    re.compile(r"\b(?:on\s+the\s+(?:left|right|top|bottom)|(?:left|right|top|bottom)\s+side|in\s+the\s+center|what\s+(?:is|are)\s+(?:in|here))\b", re.IGNORECASE),
)

_SUGGESTED_NORMALIZED = frozenset(q.lower().strip() for q in SUGGESTED_IMAGE_QUESTIONS)


@dataclass(frozen=True)
class GuardDecision:
    """Result of Level 1/2/3 security validation."""

    allowed: bool
    level: int  # 0 when allowed; 1, 2, or 3 when blocked
    message: str


@dataclass(frozen=True)
class RateStatus:
    """Snapshot of a client IP's image quota over the rolling 20-minute window."""

    ip: str
    used: int
    limit: int
    remaining: int
    window_seconds: int
    reset_seconds: int
    allowed: bool


def _coco_vocab_patterns() -> Tuple[re.Pattern[str], ...]:
    terms = set(COCO_CLASSES) | set(CLASS_ALIASES.keys())
    escaped = sorted((re.escape(t) for t in terms), key=len, reverse=True)
    return (re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE),)


_COCO_PATTERN = _coco_vocab_patterns()[0]


def validate_image_bytes(raw_bytes: bytes, filename: str = "") -> Tuple[bool, Optional[Image.Image], str]:
    """Level 1 guard: verify extension, byte size, real image headers, and dimensions."""
    if filename:
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            return False, None, INVALID_FILE_MESSAGE

    if not raw_bytes or len(raw_bytes) > MAX_IMAGE_BYTES:
        return False, None, INVALID_FILE_MESSAGE

    old_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()

        with Image.open(io.BytesIO(raw_bytes)) as img:
            w, h = img.size
            if w <= 0 or h <= 0 or (w * h) > MAX_IMAGE_PIXELS:
                return False, None, INVALID_FILE_MESSAGE
            clean_rgb = img.convert("RGB")
            return True, clean_rgb, ""
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return False, None, INVALID_FILE_MESSAGE
    finally:
        Image.MAX_IMAGE_PIXELS = old_max_pixels


def validate_user_prompt(
    prompt: str,
    new_image_uploaded: bool = False,
) -> GuardDecision:
    """Level 2 guard: block cracking/off-topic inputs and allow image-related queries."""
    cleaned = (prompt or "").strip()

    if not cleaned:
        if new_image_uploaded:
            return GuardDecision(allowed=True, level=0, message="")
        return GuardDecision(allowed=False, level=2, message=REFUSAL_MESSAGE)

    for pattern in _BLOCKED_PATTERNS:
        if pattern.search(cleaned):
            return GuardDecision(allowed=False, level=2, message=REFUSAL_MESSAGE)

    lowered = cleaned.lower()
    if lowered in _SUGGESTED_NORMALIZED:
        return GuardDecision(allowed=True, level=0, message="")

    words = set(re.findall(r"[a-z0-9]+", lowered))
    has_vision_keyword = bool(words & _VISION_KEYWORDS)
    has_vision_phrase = any(p.search(cleaned) for p in _VISION_PHRASES)
    has_coco_term = bool(_COCO_PATTERN.search(lowered))

    if has_vision_keyword or has_vision_phrase or has_coco_term:
        return GuardDecision(allowed=True, level=0, message="")

    return GuardDecision(allowed=False, level=2, message=REFUSAL_MESSAGE)


def extract_client_ip(
    headers: Optional[Mapping[str, Any]] = None,
    direct_ip: Optional[str] = None,
) -> str:
    """Extract normalized client IP from proxy headers, preferring public client IPs."""
    candidates: List[str] = []
    if headers:
        lowered = {str(k).lower(): str(v).strip() for k, v in headers.items() if v}
        for key in ("cf-connecting-ip", "true-client-ip", "x-forwarded-for", "x-real-ip"):
            raw = lowered.get(key, "")
            if raw:
                for part in raw.split(","):
                    cleaned = part.strip()
                    if cleaned:
                        candidates.append(cleaned[:64])

    if direct_ip and str(direct_ip).strip():
        candidates.append(str(direct_ip).strip()[:64])

    for candidate in candidates:
        try:
            addr = ipaddress.ip_address(candidate)
            if not (addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_unspecified or addr.is_multicast):
                return candidate
        except ValueError:
            continue

    return candidates[0] if candidates else "127.0.0.1"


def format_wait_time(seconds: int) -> str:
    """Format cooldown seconds into readable minutes and seconds."""
    secs = max(1, int(seconds))
    mins, rem = divmod(secs, 60)
    if mins > 0 and rem > 0:
        return f"{mins}m {rem}s"
    if mins > 0:
        return f"{mins}m"
    return f"{rem}s"


class IPRateTracker:
    """Level 3 guard: tracks up to 10 image uploads per 20-minute sliding window per IP."""

    def __init__(
        self,
        max_images: int = RATE_LIMIT_MAX_IMAGES,
        window_seconds: int = RATE_LIMIT_WINDOW_SECONDS,
        store_path: Optional[Path] = None,
    ) -> None:
        self.max_images = max_images
        self.window_seconds = window_seconds
        self.store_path = store_path or (Path(tempfile.gettempdir()) / "ai_vision_ip_rate_limit.json")
        self._lock = threading.Lock()
        self._records: Dict[str, List[float]] = self._load_store()

    def _load_store(self) -> Dict[str, List[float]]:
        if not self.store_path.exists():
            return {}
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return {}
            cleaned: Dict[str, List[float]] = {}
            for k, vals in raw.items():
                if isinstance(k, str) and isinstance(vals, list):
                    cleaned[k] = [float(x) for x in vals if isinstance(x, (int, float))]
            return cleaned
        except (OSError, ValueError, TypeError):
            return {}

    def _save_store(self) -> None:
        try:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            self.store_path.write_text(json.dumps(self._records), encoding="utf-8")
        except OSError:
            # Non-fatal if container temp disk is read-only; in-memory lock still protects session.
            pass

    def _prune(self, ip: str, now: float) -> List[float]:
        cutoff = now - self.window_seconds
        active = [ts for ts in self._records.get(ip, []) if ts > cutoff]
        if active:
            self._records[ip] = active
        else:
            self._records.pop(ip, None)
        return active

    def _build_status(self, ip: str, active: List[float], now: float) -> RateStatus:
        used = len(active)
        remaining = max(0, self.max_images - used)
        reset_seconds = 0
        if active:
            oldest_expiry = active[0] + self.window_seconds
            reset_seconds = max(0, int(math.ceil(oldest_expiry - now)))
        return RateStatus(
            ip=ip,
            used=used,
            limit=self.max_images,
            remaining=remaining,
            window_seconds=self.window_seconds,
            reset_seconds=reset_seconds,
            allowed=used < self.max_images,
        )

    def get_status(self, ip: str, now: Optional[float] = None) -> RateStatus:
        """Inspect current quota usage for an IP without consuming a slot."""
        current = time.time() if now is None else now
        with self._lock:
            active = self._prune(ip, current)
            return self._build_status(ip, active, current)

    def consume_image(self, ip: str, now: Optional[float] = None) -> Tuple[bool, RateStatus]:
        """Record one image submission for the IP if under the 20-minute limit."""
        current = time.time() if now is None else now
        with self._lock:
            active = self._prune(ip, current)
            if len(active) >= self.max_images:
                self._save_store()
                return False, self._build_status(ip, active, current)

            active.append(current)
            self._records[ip] = active
            self._save_store()
            return True, self._build_status(ip, active, current)
