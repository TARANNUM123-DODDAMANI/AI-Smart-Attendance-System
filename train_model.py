import cv2
import os
import numpy as np
from PIL import Image

path = 'dataset'

recognizer = cv2.face.LBPHFaceRecognizer_create()

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

faces = []
ids = []

label_ids = {}
current_id = 0

for root, dirs, files in os.walk(path):

    for file in files:

        if file.endswith("jpg") or file.endswith("png"):

            path_img = os.path.join(root, file)

            person_name = os.path.basename(root)

            if person_name not in label_ids:
                label_ids[person_name] = current_id
                current_id += 1

            id = label_ids[person_name]

            pil_image = Image.open(path_img).convert('L')

            image_np = np.array(pil_image, 'uint8')

            faces_detected = face_detector.detectMultiScale(image_np)

            for (x, y, w, h) in faces_detected:

                faces.append(image_np[y:y+h, x:x+w])

                ids.append(id)

recognizer.train(faces, np.array(ids))

recognizer.save('trainer/trainer.yml')

print("Model Trained Successfully")