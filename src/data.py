import tensorflow as tf
from src import config as C

AUTOTUNE = tf.data.AUTOTUNE


def load_datasets(data_dir=C.DATA_DIR):
    train = tf.keras.utils.image_dataset_from_directory(
        data_dir, validation_split=C.VAL_SPLIT, subset="training", seed=C.SEED,
        image_size=C.IMG_SIZE, batch_size=C.BATCH_SIZE, label_mode="categorical")
    val_full = tf.keras.utils.image_dataset_from_directory(
        data_dir, validation_split=C.VAL_SPLIT, subset="validation", seed=C.SEED,
        image_size=C.IMG_SIZE, batch_size=C.BATCH_SIZE, label_mode="categorical")
    class_names = train.class_names

    n = tf.data.experimental.cardinality(val_full).numpy()
    val = val_full.take(n // 2)
    test = val_full.skip(n // 2)

    train = train.shuffle(1000, seed=C.SEED).prefetch(AUTOTUNE)
    val = val.cache().prefetch(AUTOTUNE)
    test = test.cache().prefetch(AUTOTUNE)
    return train, val, test, class_names


def augmentation():
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.1),
    ], name="augmentation")
