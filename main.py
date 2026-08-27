import cv2
import face_recognition
import pickle
import numpy as np
import pandas as pd
import os
from datetime import datetime

# Load Encodings
with open("encodings.pkl", "rb") as f:
    data = pickle.load(f)

knownEncodings = data["encodings"]
knownNames = data["names"]

attendance_file = "attendance.csv"

# Create attendance file if not exists
if not os.path.exists(attendance_file):
    df = pd.DataFrame(columns=["Name", "Date", "Time"])
    df.to_csv(attendance_file, index=False)

cap = cv2.VideoCapture(0)

print("Face Attendance System Started...")
print("Press Q to Exit")

while True:

    success, frame = cap.read()

    if not success:
        break

    small = cv2.resize(frame, (0,0), fx=0.25, fy=0.25)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    faces = face_recognition.face_locations(rgb)
    encodes = face_recognition.face_encodings(rgb, faces)

    for encodeFace, faceLoc in zip(encodes, faces):

        matches = face_recognition.compare_faces(knownEncodings, encodeFace)
        faceDis = face_recognition.face_distance(knownEncodings, encodeFace)

        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:

            name = knownNames[matchIndex].upper()

            y1,x2,y2,x1 = faceLoc

            y1*=4
            x2*=4
            y2*=4
            x1*=4

            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
            cv2.rectangle(frame,(x1,y2-35),(x2,y2),(0,255,0),cv2.FILLED)

            cv2.putText(frame,name,(x1+6,y2-6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255,255,255),
                        2)

            now = datetime.now()

            date = now.strftime("%d-%m-%Y")
            time = now.strftime("%H:%M:%S")

            df = pd.read_csv(attendance_file)

            if not ((df["Name"] == name) & (df["Date"] == date)).any():

                df.loc[len(df)] = [name, date, time]
                df.to_csv(attendance_file, index=False)

    cv2.imshow("Face Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()