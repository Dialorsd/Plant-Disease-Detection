import json
import tensorflow as tf
from src import config as C
from src.data import load_datasets
from src.model import build_mobilenet


def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="categorical_crossentropy", metrics=["accuracy"])


def main():
    C.MODEL_DIR.mkdir(exist_ok=True)
    train, val, test, classes = load_datasets()
    model, base = build_mobilenet(len(classes))

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(C.MODEL_PATH, save_best_only=True),
    ]

    compile_model(model, C.LR_HEAD)
    model.fit(train, validation_data=val, epochs=C.EPOCHS_HEAD, callbacks=callbacks)

    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    compile_model(model, C.LR_FINE)
    model.fit(train, validation_data=val, epochs=C.EPOCHS_FINE, callbacks=callbacks)

    loss, acc = model.evaluate(test)
    print(f"Test accuracy: {acc:.4f}")
    model.save(C.MODEL_PATH)
    C.CLASSES_PATH.write_text(json.dumps(classes, indent=2))


if __name__ == "__main__":
    main()
