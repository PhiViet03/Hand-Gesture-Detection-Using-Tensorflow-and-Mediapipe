# Rock Paper Scissors Gesture Recognition

A real-time hand gesture recognition system that classifies Rock, Paper, and Scissors 
using MediaPipe hand landmarks and a TensorFlow neural network.

**100% test accuracy across 410 samples — zero misclassifications.**

---

## Demo

![Confusion Matrix](confusion_matrix.png)

Every single prediction was correct across all three gestures.

---

## How it works

1. Webcam captures live video frame by frame
2. MediaPipe extracts 21 hand landmark coordinates (x, y, z) per frame
3. Landmarks are normalized relative to the wrist position
4. A trained TensorFlow model classifies the gesture from the 63 normalized features
5. Result displays on screen with confidence percentage — only shown if above 80%

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Hand tracking | MediaPipe |
| Model training | TensorFlow / Keras |
| Camera feed | OpenCV |
| Dataset | Kaggle RPS dataset |
| Notebook | Jupyter |

---

## Project Structure
```
├── gesture_recognition.ipynb  # Full training pipeline
├── HandDetectionCamera.py     # Live webcam demo
├── landmarks.csv              # Extracted landmark features
├── confusion_matrix.png       # Model evaluation
└── training_curves.png        # Loss and accuracy over epochs
```
---

## Run the live demo

```bash
pip install opencv-python mediapipe tensorflow numpy
python HandDetectionCamera.py
```

Make sure `gesture_model.h5` and `label_classes.npy` are in the same folder.
Press `Q` to quit.

---

## Model details

- **Input:** 63 features (21 landmarks × x, y, z), wrist-normalized
- **Output:** 3 classes — rock, paper, scissors
- **Confidence threshold:** 80% — below that it shows "Unsure"
- **Test accuracy:** 100% (410 samples)
