# CNN OCR Test

This folder contains a separate CNN-only OCR test for IAM word images. It keeps the existing OCR scaffold untouched and gives you a second baseline to compare.

## Idea

The model uses convolutional blocks followed by a 1D convolution head and CTC decoding. It is still sequence recognition, but without recurrent layers, so it is a useful test of how far a CNN-heavy OCR baseline can go on IAM.

## Inputs

Reuse the CSV splits produced by the existing IAM prep script:

- `data/processed/train.csv`
- `data/processed/val.csv`

## Train

```bash
python cnn_ocr_test/train_cnn_ctc.py --train-csv data/processed/train.csv --val-csv data/processed/val.csv --output-dir artifacts_cnn --epochs 10
```

## Inference

```bash
python cnn_ocr_test/infer_cnn_ctc.py --model artifacts_cnn/cnn_ocr_model.keras --charset artifacts_cnn/charset.json --image /path/to/sample.png
```

## Output

- `artifacts_cnn/cnn_ocr_model.keras`
- `artifacts_cnn/final_cnn_ocr_model.keras`
- `artifacts_cnn/charset.json`
- `artifacts_cnn/training_log.csv`
