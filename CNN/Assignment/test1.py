# Used fine tune model from MobileNetV2 to classify horse, donkey, and zebra in real-time using webcam feed.

import cv2 
import numpy as np 
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.models import load_model


def MarvellousImageClassifier():
    # 1) load the trained model
    model = load_model("animal_classifier_horse_donkey_zebra.h5")
    # IMPORTANT: order must match training
    CLASS_NAMES = ['donkey', 'horse', 'zebra']

    IMG_SIZE = 224
    CONFIDENCE_THRESHOLD = 0.7

    # 2)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break

        # 3) Preprocess frame
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = np.expand_dims(img, axis=0).astype(np.float32)
        img = preprocess_input(img)

        # 4) Model prediction
        preds = model.predict(img, verbose=0)
        class_id = np.argmax(preds[0])
        confidence = preds[0][class_id]
        label_name = CLASS_NAMES[class_id]

        # 5) Display logic
        label = f"{label_name}: {confidence * 100:.2f}%"

        if confidence >= CONFIDENCE_THRESHOLD:
            if label_name == "zebra":
                color = (0, 255, 0)      # Green for zebra
            elif label_name == "horse":
                color = (255, 0, 0)      # Blue for horse
            else:
                color = (0, 165, 255)    # Orange for donkey

            cv2.putText(
                frame,
                label,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                2,
                cv2.LINE_AA
            )

        cv2.imshow("Horse / Donkey / Zebra Classifier", frame)

        # 6)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 7)
    cap.release()
    cv2.destroyAllWindows()

def main():
    MarvellousImageClassifier()

if __name__ == "__main__":
    main()