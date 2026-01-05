# Specific class - Zebra

import cv2 
import numpy as np 
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
import os
import requests
from PIL import Image


def MarvellousImageClassifier():
    # 1) 
    model = MobileNetV2(weights='imagenet')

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

        # 3)
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img, (224, 224))
        x = np.expand_dims(img_resized, axis=0).astype(np.float32)
        x = preprocess_input(x)

        # 4)
        preds = model.predict(x, verbose=0)
        # print(preds)
        decoded = decode_predictions(preds, top=1)[0][0] # (class_id, class_name, score)
        # print("decoded ",decoded)
        label = f"{decoded[1]}: {decoded[2]*100:.2f}%"

        if decoded[1]=="zebra":
            # 5)
            cv2.putText(frame, label, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,(0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow("Real-time CNN Classification (MobileNetV2)", frame)

        # 6)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 7)
    cap.release()
    cv2.destroyAllWindows()

# def calculate_accuracy(model, dataset_path):
#     """
#     Calculate accuracy of the model on a predefined dataset.
#     dataset_path: Path to the dataset folder. Each subfolder should represent a class.
#     """
#     correct_predictions = 0
#     total_predictions = 0

#     for class_name in os.listdir(dataset_path):
#         class_path = os.path.join(dataset_path, class_name)
#         if not os.path.isdir(class_path):
#             continue

#         for image_name in os.listdir(class_path):
#             image_path = os.path.join(class_path, image_name)
#             img = cv2.imread(image_path)
#             if img is None:
#                 continue

#             img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#             img_resized = cv2.resize(img, (224, 224))
#             x = np.expand_dims(img_resized, axis=0).astype(np.float32)
#             x = preprocess_input(x)

#             preds = model.predict(x, verbose=0)
#             decoded = decode_predictions(preds, top=1)[0][0]  # (class_id, class_name, score)

#             if decoded[1] == class_name:
#                 correct_predictions += 1

#             total_predictions += 1

#     accuracy = (correct_predictions / total_predictions) * 100 if total_predictions > 0 else 0
#     print(f"Accuracy: {accuracy:.2f}%")

def test_predefined_images(model):
    """
    Test the model on a few predefined images from the local file system.
    """
    # List of test images (file path, true label)
    test_images = [
        ("C:\\Users\\onkar\\Downloads\\archive\\train\\zebra\\zebra1.png", "zebra"),
        ("C:\\Users\\onkar\\Downloads\\archive\\train\\horse\\horse.jpg", "horse cart"),
        ("C:\\Users\\onkar\\Downloads\\pineapple-fruit.jpg", "pineapple")
    ]

    correct_predictions = 0

    for file_path, true_label in test_images:
        try:
            img = Image.open(file_path).convert('RGB')
            img_resized = img.resize((224, 224))
            x = np.expand_dims(np.array(img_resized), axis=0).astype(np.float32)
            x = preprocess_input(x)

            preds = model.predict(x, verbose=0)
            decoded = decode_predictions(preds, top=3)[0]  # Top 3 predictions

            print(f"True Label: {true_label}")
            print("Predictions:")
            for class_id, class_name, score in decoded:
                print(f"  {class_name}: {score*100:.2f}%")

            # Check if the true label matches any of the top 3 predictions
            if any(class_name == true_label for _, class_name, _ in decoded):
                correct_predictions += 1

        except Exception as e:
            print(f"Error processing file {file_path}: {e}")

    accuracy = (correct_predictions / len(test_images)) * 100
    print(f"Accuracy on predefined images: {accuracy:.2f}%")

def main():
    model = MobileNetV2(weights='imagenet')

    # Path to the dataset folder (update this path as needed)
    # dataset_path = "path_to_your_dataset"

    # Calculate accuracy on the dataset
    # calculate_accuracy(model, dataset_path)

    # Test the model on predefined images
    test_predefined_images(model)

    # Uncomment the following line to run the real-time classifier
    # MarvellousImageClassifier()

if __name__ == "__main__":
    main()