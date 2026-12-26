import cv2
import json
import numpy as np

from tensorflow.keras.models import load_model

from database import mark_attendance

model = load_model("models/face_model.keras")

with open("models/labels.json") as f:
    labels = json.load(f)

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

camera = cv2.VideoCapture(0)

while True:

    ret, frame = camera.read()

    if not ret:
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = detector.detectMultiScale(
        gray,
        1.3,
        5
    )

    for x, y, w, h in faces:

        face = gray[y:y+h, x:x+w]

        face = cv2.resize(face, (100, 100))

        face = face.reshape(1, 100, 100, 1)

        face = face.astype("float32") / 255.0

        prediction = model.predict(
            face,
            verbose=0
        )

        confidence = np.max(prediction)

        index = np.argmax(prediction)

        if confidence >= 0.80:

            student_id = labels[index]

            mark_attendance(student_id)

            name = student_id

        else:

            name = "Unknown"

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            name,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow(
        "Face Recognition Attendance",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()

cv2.destroyAllWindows()