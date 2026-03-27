import cv2
import os
import numpy as np

dataset_path = r"C:\Users\Public\Pythonudhiya\.venv\students_faces"

faces = []
labels = []
label_map = {}
label_ids = {}   # 🔥 maps rollNo → label number
current_label = 0

print("Checking folder:", dataset_path)

if not os.path.exists(dataset_path):
    print("❌ Folder NOT found!")
    exit()

files = os.listdir(dataset_path)
print("Files found:", files)

# 🔥 FACE DETECTOR (IMPORTANT)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

for file in files:
    if file.lower().endswith(".jpg") or file.lower().endswith(".png"):

        path = os.path.join(dataset_path, file)
        print("Reading:", path)

        img = cv2.imread(path)

        if img is None:
            print("❌ Failed to load:", path)
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 🔥 extract roll number correctly
        roll_no = file.split("_")[0]   # 21CS001_1.jpg → 21CS001

        # 🔥 assign SAME label for same student
        if roll_no not in label_ids:
            label_ids[roll_no] = current_label
            label_map[current_label] = roll_no
            current_label += 1

        label = label_ids[roll_no]

        faces_detected = face_cascade.detectMultiScale(gray, 1.2, 4)

        for (x, y, w, h) in faces_detected:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200, 200))

            faces.append(face)
            labels.append(label)

print("Total faces loaded:", len(faces))

if len(faces) == 0:
    print("❌ No faces detected!")
    exit()

# 🔥 train model
model = cv2.face.LBPHFaceRecognizer_create()
model.train(faces, np.array(labels))

model.save("face_model.yml")
np.save("labels.npy", label_map)

print("✅ Model trained successfully!")