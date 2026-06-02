import cv2
import os

# Enter your name
person_name = "Tarannum"

# Create dataset folder path
path = f"dataset/{person_name}"

# Create folder if not exists
os.makedirs(path, exist_ok=True)

# Load face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Open webcam
cam = cv2.VideoCapture(0)

count = 0

print("Capturing face images...")

while True:

    ret, img = cam.read()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        count += 1

        # Save image
        cv2.imwrite(
            f"{path}/{count}.jpg",
            gray[y:y+h, x:x+w]
        )

        # Draw rectangle
        cv2.rectangle(img, (x, y), (x+w, y+h),
                      (255, 50, 50), 2)

        cv2.putText(img, str(count), (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (50,255,50), 2)

    cv2.imshow('Image Capture', img)

    k = cv2.waitKey(100) & 0xff

    # Stop after 50 images
    if count >= 50:
        break

cam.release()

cv2.destroyAllWindows()

print("Images Captured Successfully")