import os
import pickle
from utils import load_images, findEncodings

# Images folder path
path = "images"

print("Loading images...")
images, classNames = load_images(path)

print("Encoding faces...")
encodeListKnown = findEncodings(images)

data = {
    "encodings": encodeListKnown,
    "names": classNames
}

with open("encodings.pkl", "wb") as f:
    pickle.dump(data, f)

print("===================================")
print("Face Encoding Completed Successfully!")
print(f"Total Faces Trained: {len(classNames)}")
print("Model saved as encodings.pkl")
print("===================================")