"""Artificial Neural Network (MLPClassifier) for chatbot intent classification.

Trains and runs a 2-hidden-layer Multi-Layer Perceptron Artificial Neural Network
(64 -> 32 hidden units, ReLU activation, Adam optimizer) over normalized
unigram + bigram bag-of-words features to classify natural-language chat prompts
into structured vision tasks and extract referenced COCO object categories.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Sequence, Tuple

import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier


INTENT_LABELS: Tuple[str, ...] = (
    "detect_all",
    "count_objects",
    "find_object",
    "top_confidence",
    "spatial_info",
    "summary_stats",
    "help",
)

# Standard 80 COCO object categories
COCO_CLASSES: Tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)

# Natural-language aliases/plurals mapped to canonical COCO labels
CLASS_ALIASES: Dict[str, str] = {
    "people": "person",
    "persons": "person",
    "human": "person",
    "humans": "person",
    "man": "person",
    "men": "person",
    "woman": "person",
    "women": "person",
    "kid": "person",
    "kids": "person",
    "child": "person",
    "children": "person",
    "bike": "bicycle",
    "bikes": "bicycle",
    "bicycles": "bicycle",
    "cars": "car",
    "vehicle": "car",
    "vehicles": "car",
    "motorbike": "motorcycle",
    "motorbikes": "motorcycle",
    "motorcycles": "motorcycle",
    "plane": "airplane",
    "planes": "airplane",
    "airplanes": "airplane",
    "aeroplane": "airplane",
    "buses": "bus",
    "trains": "train",
    "trucks": "truck",
    "boats": "boat",
    "dogs": "dog",
    "puppies": "dog",
    "cats": "cat",
    "kittens": "cat",
    "birds": "bird",
    "horses": "horse",
    "cows": "cow",
    "bottles": "bottle",
    "cups": "cup",
    "mugs": "cup",
    "chairs": "chair",
    "sofa": "couch",
    "sofas": "couch",
    "couches": "couch",
    "table": "dining table",
    "tables": "dining table",
    "television": "tv",
    "screen": "tv",
    "monitor": "tv",
    "laptops": "laptop",
    "computer": "laptop",
    "computers": "laptop",
    "phone": "cell phone",
    "phones": "cell phone",
    "cellphone": "cell phone",
    "cellphones": "cell phone",
    "smartphone": "cell phone",
    "mobile": "cell phone",
    "books": "book",
    "bags": "backpack",
    "bag": "backpack",
    "backpacks": "backpack",
    "handbags": "handbag",
    "clocks": "clock",
    "plant": "potted plant",
    "plants": "potted plant",
    "trees": "potted plant",
    "apples": "apple",
    "bananas": "banana",
    "oranges": "orange",
    "pizzas": "pizza",
    "cakes": "cake",
    "donuts": "donut",
    "knives": "knife",
    "spoons": "spoon",
    "forks": "fork",
    "bowls": "bowl",
    "umbrellas": "umbrella",
}

TRAINING_SAMPLES: Tuple[Tuple[str, str], ...] = (
    # detect_all
    ("detect all objects in this image", "detect_all"),
    ("what is in this image", "detect_all"),
    ("what objects do you see", "detect_all"),
    ("scan this photo and label everything", "detect_all"),
    ("identify all items in the picture", "detect_all"),
    ("analyze this image", "detect_all"),
    ("show all detections with boxes", "detect_all"),
    ("find everything in this photo", "detect_all"),
    ("detect objects", "detect_all"),
    ("run object detection", "detect_all"),
    ("what can you spot here", "detect_all"),
    ("label every object", "detect_all"),
    # count_objects
    ("how many objects are there", "count_objects"),
    ("count all items in the image", "count_objects"),
    ("how many people are in this photo", "count_objects"),
    ("count the cars", "count_objects"),
    ("give me the total count of objects", "count_objects"),
    ("how many dogs do you detect", "count_objects"),
    ("number of objects detected", "count_objects"),
    ("tell me how many chairs are visible", "count_objects"),
    ("total items count", "count_objects"),
    ("count each class", "count_objects"),
    ("how many buses are here", "count_objects"),
    ("number of persons in frame", "count_objects"),
    # find_object
    ("is there a car in this picture", "find_object"),
    ("find the person in the image", "find_object"),
    ("show only laptops", "find_object"),
    ("locate all bottles", "find_object"),
    ("highlight the dog", "find_object"),
    ("do you see a bicycle", "find_object"),
    ("filter detections for bus", "find_object"),
    ("check if a cell phone is present", "find_object"),
    ("only show chairs", "find_object"),
    ("look for cats in the photo", "find_object"),
    ("is there any backpack", "find_object"),
    ("find traffic light", "find_object"),
    # top_confidence
    ("what is the highest confidence object", "top_confidence"),
    ("which detection are you most certain about", "top_confidence"),
    ("show the top prediction", "top_confidence"),
    ("what is the best confidence score", "top_confidence"),
    ("most confident prediction", "top_confidence"),
    ("which object has max score", "top_confidence"),
    ("lowest and highest confidence", "top_confidence"),
    ("strongest detection in the image", "top_confidence"),
    ("rank detections by confidence", "top_confidence"),
    ("most reliable object detected", "top_confidence"),
    # spatial_info
    ("where are the objects located", "spatial_info"),
    ("what is on the left side", "spatial_info"),
    ("what is on the right side of the image", "spatial_info"),
    ("give bounding box coordinates", "spatial_info"),
    ("where is the car positioned", "spatial_info"),
    ("describe positions in the center", "spatial_info"),
    ("show top and bottom positions", "spatial_info"),
    ("location of each detected item", "spatial_info"),
    ("which items are near the center", "spatial_info"),
    ("spatial layout of objects", "spatial_info"),
    # summary_stats
    ("summarize the image", "summary_stats"),
    ("give me an overview of the picture", "summary_stats"),
    ("show image resolution and colors", "summary_stats"),
    ("what are the image dimensions and brightness", "summary_stats"),
    ("describe the scene summary", "summary_stats"),
    ("list unique object categories", "summary_stats"),
    ("image properties and stats", "summary_stats"),
    ("tell me image width height and dominant color", "summary_stats"),
    ("quick summary of detections", "summary_stats"),
    ("give me full image stats", "summary_stats"),
    # help
    ("help", "help"),
    ("what can you do", "help"),
    ("how do i use this chatbot", "help"),
    ("list supported object classes", "help"),
    ("which objects can you recognize", "help"),
    ("show available commands", "help"),
    ("explain your features", "help"),
    ("hello what tasks do you support", "help"),
    ("what classes are in coco", "help"),
    ("instructions please", "help"),
)


def tokenize(text: str) -> List[str]:
    """Lowercase and extract unigram + bigram tokens for bag-of-words encoding."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    return words + bigrams


def extract_target_classes(text: str) -> List[str]:
    """Return canonical COCO class labels mentioned in a prompt, ordered by appearance."""
    lowered = f" {re.sub(r'[^a-z0-9 ]+', ' ', text.lower())} "
    matches: List[Tuple[int, str]] = []

    for label in sorted(COCO_CLASSES, key=len, reverse=True):
        pos = lowered.find(f" {label} ")
        if pos != -1:
            matches.append((pos, label))

    for alias, canonical in CLASS_ALIASES.items():
        pos = lowered.find(f" {alias} ")
        if pos != -1:
            matches.append((pos, canonical))

    matches.sort(key=lambda item: item[0])
    ordered: List[str] = []
    for _, canonical in matches:
        if canonical not in ordered:
            ordered.append(canonical)
    return ordered


@dataclass(frozen=True)
class IntentPrediction:
    intent: str
    confidence: float
    target_classes: Tuple[str, ...]
    probabilities: Dict[str, float]


@dataclass(frozen=True)
class IntentTrainingMetrics:
    epochs: int
    vocab_size: int
    sample_count: int
    final_loss: float
    train_accuracy: float


class IntentANNClassifier:
    """Trains/loads a 2-hidden-layer MLP Artificial Neural Network for intent routing."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = model_path
        self.vocab: Dict[str, int] = {}
        self.model: MLPClassifier | None = None
        self.metrics: IntentTrainingMetrics | None = None
        self._load_or_train()

    def _build_vocab(self, texts: Sequence[str]) -> Dict[str, int]:
        tokens = sorted({tok for txt in texts for tok in tokenize(txt)})
        return {tok: idx for idx, tok in enumerate(tokens)}

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for row, txt in enumerate(texts):
            for tok in tokenize(txt):
                idx = self.vocab.get(tok)
                if idx is not None:
                    matrix[row, idx] += 1.0
            norm = np.linalg.norm(matrix[row])
            if norm > 0:
                matrix[row] /= norm
        return matrix

    def _load_or_train(self) -> None:
        if self.model_path and self.model_path.exists():
            bundle = joblib.load(self.model_path)
            self.vocab = bundle["vocab"]
            self.model = bundle["model"]
            self.metrics = bundle["metrics"]
            return
        self.train()

    def train(self, max_iter: int = 400) -> IntentTrainingMetrics:
        texts = [sample[0] for sample in TRAINING_SAMPLES]
        y_train = np.array([INTENT_LABELS.index(sample[1]) for sample in TRAINING_SAMPLES], dtype=np.int64)

        self.vocab = self._build_vocab(texts)
        x_train = self._encode(texts)

        mlp = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-3,
            learning_rate_init=0.01,
            max_iter=max_iter,
            random_state=42,
        )
        mlp.fit(x_train, y_train)
        accuracy = float(mlp.score(x_train, y_train))

        self.model = mlp
        self.metrics = IntentTrainingMetrics(
            epochs=int(mlp.n_iter_),
            vocab_size=len(self.vocab),
            sample_count=len(texts),
            final_loss=round(float(mlp.loss_), 5),
            train_accuracy=round(accuracy, 4),
        )

        if self.model_path:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {"vocab": self.vocab, "model": mlp, "metrics": self.metrics},
                self.model_path,
            )

        return self.metrics

    def predict(self, text: str) -> IntentPrediction:
        if self.model is None:
            self._load_or_train()
        assert self.model is not None

        cleaned = text.strip()
        target_classes = tuple(extract_target_classes(cleaned))
        if not cleaned:
            probs = {lbl: (1.0 if lbl == "detect_all" else 0.0) for lbl in INTENT_LABELS}
            return IntentPrediction("detect_all", 1.0, (), probs)

        vec = self._encode([cleaned])
        probs_arr = self.model.predict_proba(vec)[0]

        prob_dict = {
            INTENT_LABELS[int(cls_idx)]: round(float(prob), 4)
            for cls_idx, prob in zip(self.model.classes_, probs_arr)
        }
        best_pos = int(np.argmax(probs_arr))
        best_intent = INTENT_LABELS[int(self.model.classes_[best_pos])]
        best_conf = float(probs_arr[best_pos])

        lower = cleaned.lower()
        if any(k in lower for k in ("how many", "count", "number of", "total")):
            best_intent = "count_objects"
        elif target_classes and best_conf < 0.55:
            best_intent = "find_object"

        return IntentPrediction(
            intent=best_intent,
            confidence=round(best_conf, 4),
            target_classes=target_classes,
            probabilities=prob_dict,
        )
