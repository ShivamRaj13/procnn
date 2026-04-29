import cv2
import numpy as np
from tensorflow.keras.models import load_model
import mediapipe as mp
from src.train import train_model
import os

# -------------------------
# Train model if not exists
# -------------------------
if not os.path.exists("my_model.keras"):
    train_model()

model = load_model("my_model.keras")

# -------------------------
# Mediapipe setup
# -------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# -------------------------
# Camera
# -------------------------
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame,1)

    # Frame size
    h, w, _ = frame.shape

    # -------------------------
    # Adjustable Boxes
    # -------------------------

    digit_x1, digit_y1 = 50, 80
    digit_x2, digit_y2 = 250, 280

    hand_x1, hand_y1 = 350, 80
    hand_x2, hand_y2 = 600, 330

    digit_roi = frame[digit_y1:digit_y2, digit_x1:digit_x2]
    hand_roi = frame[hand_y1:hand_y2, hand_x1:hand_x2]

    cv2.rectangle(frame,(digit_x1,digit_y1),(digit_x2,digit_y2),(0,255,0),2)
    cv2.rectangle(frame,(hand_x1,hand_y1),(hand_x2,hand_y2),(255,0,0),2)

    # -------------------------
    # Digit Recognition
    # -------------------------

    gray = cv2.cvtColor(digit_roi, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray,(5,5),0)

    _, thresh = cv2.threshold(blur,120,255,cv2.THRESH_BINARY_INV)

    digit = cv2.resize(thresh,(28,28))

    digit = digit.astype("float32")/255.0

    digit = digit.reshape(1,28,28,1)

    prediction = model.predict(digit,verbose=0)

    digit_value = np.argmax(prediction)

    # -------------------------
    # Finger Detection
    # -------------------------

    rgb = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    fingers = 0

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                hand_roi,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            landmarks = hand_landmarks.landmark

            tip_ids = [8,12,16,20]

            for tip in tip_ids:

                if landmarks[tip].y < landmarks[tip-2].y:
                    fingers += 1

    # -------------------------
    # Display
    # -------------------------

    cv2.putText(frame,f"Digit: {digit_value}",(digit_x1,50),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

    cv2.putText(frame,f"Fingers: {fingers}",(hand_x1,50),
                cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,0),2)

    cv2.imshow("AI Digit + Finger Recognition",frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()