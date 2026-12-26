import os
import json
import cv2
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)

X = []
Y = []

for student in os.listdir("dataset"):

    folder = os.path.join("dataset", student)

    if not os.path.isdir(folder):
        continue

    for image_name in os.listdir(folder):

        path = os.path.join(folder, image_name)

        image = cv2.imread(path, 0)

        if image is None:
            continue

        image = cv2.resize(image, (100, 100))

        X.append(image)
        Y.append(student)

X = np.array(X).reshape(-1, 100, 100, 1)

X = X.astype("float32") / 255.0

encoder = LabelEncoder()

Y = encoder.fit_transform(Y)

if len(encoder.classes_) < 2:
    raise ValueError("Register at least two students.")

if min(np.bincount(Y)) < 2:
    raise ValueError("Collect at least two images per student.")

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42,
    stratify=Y
)

model = Sequential([

    Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(100, 100, 1)
    ),

    MaxPooling2D(2, 2),

    Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D(2, 2),

    Flatten(),

    Dense(128, activation="relu"),

    Dropout(0.4),

    Dense(
        len(encoder.classes_),
        activation="softmax"
    )
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    X_train,
    Y_train,
    epochs=20,
    batch_size=16,
    validation_split=0.2
)

loss, accuracy = model.evaluate(
    X_test,
    Y_test
)

print("Test accuracy:", accuracy)

os.makedirs("models", exist_ok=True)

model.save("models/face_model.keras")

with open("models/labels.json", "w") as f:
    json.dump(encoder.classes_.tolist(), f)

print("CNN model trained successfully!")