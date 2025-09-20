from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers


IMG_HEIGHT = 64
IMG_WIDTH = 256
BATCH_SIZE = 32
MAX_LABEL_LENGTH = 32


def build_charset(texts: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    charset = sorted({char for text in texts for char in text})
    char_to_num = {char: index + 1 for index, char in enumerate(charset)}
    num_to_char = {index + 1: char for index, char in enumerate(charset)}
    return char_to_num, num_to_char


def text_to_labels(text: str, char_to_num: dict[str, int]) -> list[int]:
    return [char_to_num[char] for char in text if char in char_to_num]


def load_image(path: tf.Tensor) -> tf.Tensor:
    image = tf.io.read_file(path)
    image = tf.image.decode_png(image, channels=1)
    image = tf.image.convert_image_dtype(image, tf.float32)
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
    image = tf.transpose(image, perm=[1, 0, 2])
    return image


def build_dataset(df: pd.DataFrame, char_to_num: dict[str, int], training: bool) -> tf.data.Dataset:
    paths = df["image_path"].values
    labels = tf.keras.utils.pad_sequences(
        [text_to_labels(text, char_to_num)[:MAX_LABEL_LENGTH] for text in df["text"].tolist()],
        maxlen=MAX_LABEL_LENGTH,
        padding="post",
        truncating="post",
        value=0,
        dtype="int32",
    )

    path_ds = tf.data.Dataset.from_tensor_slices(paths)
    label_ds = tf.data.Dataset.from_tensor_slices(labels)
    dataset = tf.data.Dataset.zip((path_ds, label_ds))

    def _process(path: tf.Tensor, label: tf.Tensor):
        image = load_image(path)
        label = label[:MAX_LABEL_LENGTH]
        return {"image": image, "label": label}

    dataset = dataset.map(_process, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        dataset = dataset.shuffle(1024)
        dataset = dataset.repeat()
    dataset = dataset.padded_batch(
        BATCH_SIZE,
        padded_shapes={"image": [IMG_WIDTH, IMG_HEIGHT, 1], "label": [MAX_LABEL_LENGTH]},
        padding_values={"image": tf.constant(0.0, dtype=tf.float32), "label": tf.constant(0, dtype=tf.int32)},
    )
    return dataset.prefetch(tf.data.AUTOTUNE)


def ctc_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    batch_size = tf.shape(y_true)[0]
    label_length = tf.math.count_nonzero(y_true, axis=1, dtype=tf.int32)
    input_length = tf.fill([batch_size, 1], tf.shape(y_pred)[1])
    label_length = tf.expand_dims(label_length, axis=1)
    return tf.keras.backend.ctc_batch_cost(y_true, y_pred, input_length, label_length)


def build_model(num_classes: int) -> tf.keras.Model:
    image_input = layers.Input(shape=(IMG_WIDTH, IMG_HEIGHT, 1), name="image")
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(image_input)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 1))(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 1))(x)

    x = layers.Permute((2, 1, 3))(x)
    x = layers.Reshape((-1, x.shape[2] * x.shape[3]))(x)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    output = layers.Dense(num_classes + 1, activation="softmax", name="probabilities")(x)

    model = tf.keras.Model(inputs=image_input, outputs=output)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=ctc_loss)
    return model


def decode_batch(predictions: np.ndarray, num_to_char: dict[int, str]) -> list[str]:
    input_length = np.ones(predictions.shape[0]) * predictions.shape[1]
    decoded, _ = tf.keras.backend.ctc_decode(predictions, input_length=input_length, greedy=True)
    outputs = []
    for sequence in decoded[0].numpy():
        text = "".join(num_to_char.get(token, "") for token in sequence if token != -1)
        outputs.append(text)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a CNN-CTC OCR baseline on IAM words.")
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    train_df = pd.read_csv(args.train_csv)
    val_df = pd.read_csv(args.val_csv)

    char_to_num, num_to_char = build_charset(train_df["text"].tolist())
    train_ds = build_dataset(train_df, char_to_num, training=True)
    val_ds = build_dataset(val_df, char_to_num, training=False)

    model = build_model(len(char_to_num))
    steps_per_epoch = max(1, len(train_df) // BATCH_SIZE)
    validation_steps = max(1, len(val_df) // BATCH_SIZE)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(output_dir / "ocr_model.keras", save_best_only=True, monitor="val_loss"),
        tf.keras.callbacks.CSVLogger(output_dir / "training_log.csv"),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks,
    )

    model.save(output_dir / "final_model.keras")
    with (output_dir / "charset.json").open("w", encoding="utf-8") as handle:
        json.dump({"char_to_num": char_to_num, "num_to_char": num_to_char}, handle, indent=2)

    print(history.history)


if __name__ == "__main__":
    main()
