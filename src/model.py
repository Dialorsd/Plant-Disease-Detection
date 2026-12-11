import tensorflow as tf
from src import config as C
from src.data import augmentation


def build_model(num_classes):
    L = tf.keras.layers
    model = tf.keras.Sequential([
        L.Input(shape=C.IMG_SIZE + (3,)),
        augmentation(),
        L.Rescaling(1 / 255.),
        L.Conv2D(32, 3, activation="relu"),
        L.MaxPooling2D(),
        L.Conv2D(64, 3, activation="relu"),
        L.MaxPooling2D(),
        L.Conv2D(128, 3, activation="relu"),
        L.MaxPooling2D(),
        L.GlobalAveragePooling2D(),
        L.Dense(128, activation="relu"),
        L.Dropout(0.4),
        L.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model
def build_mobilenet(num_classes):
    base = tf.keras.applications.MobileNetV2(
        input_shape=C.IMG_SIZE + (3,), include_top=False, weights="imagenet")
    base.trainable = False

    inputs = tf.keras.Input(shape=C.IMG_SIZE + (3,))
    x = augmentation()(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs), base
