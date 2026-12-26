import cv2
import os
import sys

student_id = sys.argv[1]

path = f"dataset/{student_id}"

os.makedirs(path, exist_ok=True)

camera = cv2.VideoCapture(0)

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

count = 0

while True:

    ret, frame = camera.read()

    if not ret:
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray,
        1.3,
        5
    )

    for x, y, w, h in faces:

        face = gray[y:y+h, x:x+w]

        face = cv2.resize(
            face,
            (100, 100)
        )

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        cv2.imshow("Face Capture", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == 32:

            cv2.imwrite(
                f"{path}/{count}.jpg",
                face
            )

            count += 1

            print("Image saved:", count)

    cv2.imshow("Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()

cv2.destroyAllWindows()