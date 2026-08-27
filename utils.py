import cv2
import face_recognition
import os

def load_images(path):
    images = []
    classNames = []

    myList = os.listdir(path)

    for cl in myList:
        img = cv2.imread(os.path.join(path, cl))
        if img is not None:
            images.append(img)
            classNames.append(os.path.splitext(cl)[0])

    return images, classNames


def findEncodings(images):
    encodeList = []

    for img in images:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodes = face_recognition.face_encodings(rgb)

        if len(encodes) > 0:
            encodeList.append(encodes[0])

    return encodeList