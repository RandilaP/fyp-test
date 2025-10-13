from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Microsoft TrOCR inference on a single IAM image.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    processor = TrOCRProcessor.from_pretrained(model_dir)
    model = VisionEncoderDecoderModel.from_pretrained(model_dir)
    image = Image.open(args.image).convert("RGB")

    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    if torch.cuda.is_available():
        model = model.cuda()
        pixel_values = pixel_values.cuda()

    generated_ids = model.generate(pixel_values, max_length=128)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    print(text)


if __name__ == "__main__":
    main()
