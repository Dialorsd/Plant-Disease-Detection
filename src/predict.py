import json
import sys
import numpy as np
import tensorflow as tf
from PIL import Image
from src import config as C


def load():
    model = tf.keras.models.load_model(C.MODEL_PATH)
    classes = json.loads(C.CLASSES_PATH.read_text())
    return model, classes


def pretty(name):
    plant, _, disease = name.partition("___")
    plant = plant.replace("_", " ").replace(",", "")
    disease = disease.replace("_", " ").strip()
    return plant, disease


def predict(img, model, classes, top_k=3):
    img = img.convert("RGB").resize(C.IMG_SIZE)
    x = np.expand_dims(np.array(img, dtype=np.float32), 0)
    probs = model.predict(x, verbose=0)[0]
    idx = probs.argsort()[::-1][:top_k]
    return [(classes[i], float(probs[i])) for i in idx]


if __name__ == "__main__":
    model, classes = load()
    for name, p in predict(Image.open(sys.argv[1]), model, classes):
        plant, disease = pretty(name)
        print(f"{plant} - {disease}: {p:.2%}")
