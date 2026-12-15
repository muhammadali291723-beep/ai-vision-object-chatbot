# AI Vision Object Detection Chatbot

**Course:** AI / Deep Learning Lab Project  
**Student Name:** Muhammad Ali (`2530084`)  
**Institution:** Air University, Kharian Campus — Department of Computer Science  

---

## Project Overview

An interactive, local **Deep Learning Vision Chatbot** that runs 100% on CPU (no external API keys required). Upload or drop any image directly inside the chat bar and converse naturally to detect all objects, count items, locate specific classes, inspect spatial positions, rank confidence scores, and export annotated images and JSON/CSV reports.

### Dual Neural Network Architecture
1. **MLP Artificial Neural Network (`IntentANNClassifier` in [intent_ann.py](intent_ann.py)):**  
   A 2-hidden-layer Multi-Layer Perceptron (`Input -> 64 -> ReLU -> 32 -> ReLU -> Output(7)`, Adam optimizer) trained on natural-language vision prompts to classify chat queries into 7 intents (`detect_all`, `count_objects`, `find_object`, `top_confidence`, `spatial_info`, `summary_stats`, `help`) and extract target COCO object categories.
2. **YOLOv8n ONNX Object Detector (`ObjectDetector` in [detector.py](detector.py)):**  
   Executes pre-trained YOLOv8n (`yolov8n.onnx`) on CPU via ONNX Runtime (`ORT_ENABLE_ALL`, optimal 4-thread execution) with **Fast (Single Pass)** and **High-Recall (Full + 2x2 Tiles)** modes to detect 80 COCO object categories with bounding boxes, confidence percentages, frame coverage area, and 3x3 spatial positions.

---

## Project Files

- [app.py](app.py) — Streamlit interactive multimodal chat interface (`st.chat_input(accept_file=True)`).
- [chat_engine.py](chat_engine.py) — Conversational orchestrator routing ANN intents over cached YOLO detections.
- [intent_ann.py](intent_ann.py) — Scikit-Learn `MLPClassifier` ANN intent classifier, 80 COCO labels, and natural-language synonym mapping.
- [detector.py](detector.py) — YOLOv8n ONNX CPU object detector, Pillow bounding-box renderer, image stats, and JSON/CSV exporters.
- [tests/test_chatbot.py](tests/test_chatbot.py) — Automated pytest suite covering ANN accuracy, geometry, exports, and multi-turn chat.
- [LAB_REPORT.md](LAB_REPORT.md) / [LAB_REPORT.pdf](LAB_REPORT.pdf) — Complete AI / Deep Learning Lab report.

---

## How to Run Locally

```powershell
# Activate the project virtual environment
.\.venv\Scripts\Activate.ps1

# Launch the interactive chat web app
streamlit run app.py
```

Run automated tests:
```powershell
pytest -v
```
