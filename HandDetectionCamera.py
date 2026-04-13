import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf

# Load model and labels
model  = tf.keras.models.load_model('gesture_model.h5')
labels = np.load('label_classes.npy', allow_pickle=True)

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
hands    = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

CONFIDENCE_THRESHOLD = 0.80

COLORS = {
    'rock'    : (0,  140, 255),
    'paper'   : (0,  200, 100),
    'scissors': (60, 60,  200)
}

cap = cv2.VideoCapture(0)
print("Webcam started. Press Q to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Run MediaPipe
    results = hands.process(rgb)

    label_text = "No hand detected"
    color      = (150, 150, 150)

    if results.multi_hand_landmarks:
        hand_lm = results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)

        coords   = np.array([[lm.x, lm.y, lm.z] for lm in hand_lm.landmark])
        coords   = coords - coords[0]  # subtract wrist
        features = coords.flatten().reshape(1, -1).astype(np.float32)

        # Predict
        probs      = model.predict(features, verbose=0)[0]
        confidence = np.max(probs)
        gesture    = labels[np.argmax(probs)]

        if confidence >= CONFIDENCE_THRESHOLD:
            label_text = f"{gesture.upper()}  {confidence*100:.0f}%"
            color      = COLORS.get(gesture, (255, 255, 255))
        else:
            label_text = f"Unsure... ({gesture} {confidence*100:.0f}%)"

    cv2.rectangle(frame, (0, 0), (400, 50), (0, 0, 0), -1)
    cv2.putText(frame, label_text, (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)

    cv2.imshow('Rock Paper Scissors  |  Press Q to quit', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
print("Done.")