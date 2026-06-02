import cv2
import csv
from datetime import datetime

recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.read('trainer/trainer.yml')

faceCascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

names = ['Tarannum']

cam = cv2.VideoCapture(0)

font = cv2.FONT_HERSHEY_SIMPLEX

marked_names = []

while True:

    ret, img = cam.read()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        id, confidence = recognizer.predict(gray[y:y+h, x:x+w])

        if confidence < 100:

            name = names[id]

            confidence_text = "  {0}%".format(round(100 - confidence))

            if name not in marked_names:

                marked_names.append(name)

                now = datetime.now()

                time_string = now.strftime('%H:%M:%S')

                with open('attendance.csv', 'a', newline='') as f:

                    writer = csv.writer(f)

                    writer.writerow([name, time_string])

        else:

            name = "Unknown"

            confidence_text = "  {0}%".format(round(100 - confidence))

        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

        cv2.putText(img, str(name), (x+5, y-5),
                    font, 1, (255,255,255), 2)

    cv2.imshow('Attendance System', img)

    k = cv2.waitKey(10) & 0xff

    if k == 27:
        break

cam.release()

cv2.destroyAllWindows()