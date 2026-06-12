import cv2
import numpy as np
import os

faces = []
labels = []
label_map = {}
label_id = 0

for person in os.listdir("dataset"):
    person_path = "dataset/" + person
    if not os.path.isdir(person_path):
        continue

    label_map[label_id] = person

    for img_name in os.listdir(person_path):
        img = cv2.imread(person_path + "/" + img_name, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            faces.append(img)
            labels.append(label_id)

    label_id += 1

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(labels))

recognizer.save("trainer.yml")
np.save("label_map.npy", label_map)

print("Training done!")
