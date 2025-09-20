from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Iterable

from sklearn.model_selection import train_test_split


ALLOWED_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'.,-;:!?()/&+*=#$@[]"


def normalize_text(text: str) -> str:
    text = text.replace("|", " ").strip()
    filtered = []
    for char in text:
        if char in ALLOWED_CHARS or char == " ":
            filtered.append(char.lower())
    return "".join(filtered).replace("  ", " ").strip()


def iter_word_records(words_txt: Path, images_root: Path) -> Iterable[tuple[str, str]]:
    with words_txt.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split(" ")
            if len(parts) < 9:
                continue

            word_id = parts[0]
            status = parts[1]
            transcription = " ".join(parts[8:])
            if status != "ok":
                continue

            text = normalize_text(transcription)
            if not text:
                continue

            folder_1, folder_2 = word_id.split("-")[:2]
            image_path = images_root / folder_1 / f"{folder_1}-{folder_2}" / f"{word_id}.png"
            if image_path.exists():
                yield str(image_path), text


def write_csv(rows: list[tuple[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "text"])
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare IAM word-level OCR splits.")
    parser.add_argument("--iam-root", required=True, help="Path to the IAM dataset root")
    parser.add_argument("--output-dir", default="data/processed", help="Directory for CSV splits")
    parser.add_argument("--test-size", type=float, default=0.1, help="Fraction for validation and test splits")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    iam_root = Path(args.iam_root)
    words_txt = iam_root / "words.txt"
    images_root = iam_root / "words"
    output_dir = Path(args.output_dir)

    if not words_txt.exists():
        raise FileNotFoundError(f"Missing file: {words_txt}")
    if not images_root.exists():
        raise FileNotFoundError(f"Missing directory: {images_root}")

    records = list(iter_word_records(words_txt, images_root))
    if not records:
        raise RuntimeError("No usable IAM word records were found.")

    train_rows, temp_rows = train_test_split(records, test_size=args.test_size * 2, random_state=args.seed, shuffle=True)
    val_rows, test_rows = train_test_split(temp_rows, test_size=0.5, random_state=args.seed, shuffle=True)

    write_csv(train_rows, output_dir / "train.csv")
    write_csv(val_rows, output_dir / "val.csv")
    write_csv(test_rows, output_dir / "test.csv")

    print(f"Wrote {len(train_rows)} train, {len(val_rows)} val, {len(test_rows)} test samples to {output_dir}")


if __name__ == "__main__":
    main()
