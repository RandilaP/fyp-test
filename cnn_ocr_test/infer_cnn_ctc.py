from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


IMG_HEIGHT = 64
IMG_WIDTH = 256


def load_image(path: str) -> tf.Tensor:
    image = tf.io.read_file(path)
    image = tf.image.decode_png(image, channels=1)
    image = tf.image.convert_image_dtype(image, tf.float32)
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
    image = tf.transpose(image, perm=[1, 0, 2])
    return tf.expand_dims(image, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CNN-only OCR inference on a single IAM image.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--charset", required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    with Path(args.charset).open("r", encoding="utf-8") as handle:
        mapping = json.load(handle)
    num_to_char = {int(key): value for key, value in mapping["num_to_char"].items()}

    model = tf.keras.models.load_model(args.model, compile=False)
    image = load_image(args.image)
    prediction = model.predict(image, verbose=0)

    input_length = np.ones(prediction.shape[0]) * prediction.shape[1]
    decoded, _ = tf.keras.backend.ctc_decode(prediction, input_length=input_length, greedy=True)
    tokens = decoded[0].numpy()[0]
    text = "".join(num_to_char.get(token, "") for token in tokens if token != -1)
    print(text)


if __name__ == "__main__":
    main()
