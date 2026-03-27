import cv2
import numpy as np

# load model
model = cv2.face.LBPHFaceRecognizer_create()
model.read("face_model.yml")

label_map = np.load("labels.npy", allow_pickle=True).item()

# face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("❌ Camera error")
    exit()

print("✅ System Started...")

while True:
    ret, frame = cap.read()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.2, 4)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        label, confidence = model.predict(face)

        print("Confidence:", confidence)  # 🔥 debug

        # 🔥 ADJUSTED THRESHOLD
        if confidence < 100:#icccccccccccccccccccccccccccccccc
            roll_no = label_map[label]
            text = f"{roll_no}"
            color = (0, 255, 0)
        else:
            text = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, color, 2)

    cv2.imshow("Gate Camera", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()