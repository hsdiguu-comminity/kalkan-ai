
import json
import re
import subprocess
from pathlib import Path

import easyocr
import pandas as pd
import pytesseract
from PIL import Image

# Klasor yolları
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parents[1]

SAMPLES_DIR = BASE_DIR / "samples"
GROUND_TRUTH_FILE = SAMPLES_DIR / "ground_truth.csv"
RESULTS_FILE = BASE_DIR / "ocr_results.csv"

# PaddleOCR ayri Python ortami
PADDLE_PYTHON = PROJECT_DIR / ".venv-paddle" / "Scripts" / "python.exe"
PADDLE_WORKER = BASE_DIR / "paddle_ocr_worker.py"


def normalize_text(text):
    """Metni karsilastirma icin standart hale getirir."""
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def edit_distance(reference, prediction):
    """Levenshtein mesafesini hesaplar."""
    rows = len(reference) + 1
    cols = len(prediction) + 1

    dp = [[0] * cols for _ in range(rows)]

    for i in range(rows):
        dp[i][0] = i

    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if reference[i - 1] == prediction[j - 1] else 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    return dp[-1][-1]


def calculate_cer(reference, prediction):
    """Character Error Rate hesaplar."""
    reference = normalize_text(reference)
    prediction = normalize_text(prediction)

    if len(reference) == 0:
        return 0 if len(prediction) == 0 else 1

    return edit_distance(reference, prediction) / len(reference)


def calculate_wer(reference, prediction):
    """Word Error Rate hesaplar."""
    reference_words = normalize_text(reference).split()
    prediction_words = normalize_text(prediction).split()

    if len(reference_words) == 0:
        return 0 if len(prediction_words) == 0 else 1

    return edit_distance(
        reference_words,
        prediction_words
    ) / len(reference_words)


def run_tesseract(image_path):
    """Tesseract OCR calistirir."""
    image = Image.open(image_path)

    return pytesseract.image_to_string(
        image,
        lang="tur"
    )


def run_easyocr(reader, image_path):
    """EasyOCR calistirir."""
    results = reader.readtext(str(image_path))
    texts = [result[1] for result in results]

    return " ".join(texts)


def run_paddleocr_batch(image_paths):
    """PaddleOCR'u ayri sanal ortamda calistirir."""

    if not PADDLE_PYTHON.exists():
        raise FileNotFoundError(
            f"Paddle Python bulunamadi: {PADDLE_PYTHON}"
        )

    if not PADDLE_WORKER.exists():
        raise FileNotFoundError(
            f"Paddle worker bulunamadi: {PADDLE_WORKER}"
        )

    command = [
        str(PADDLE_PYTHON),
        str(PADDLE_WORKER),
        *[str(path) for path in image_paths]
    ]

    process = subprocess.run(  # noqa: S603
        command,
        capture_output=True,
        text=True,
        encoding="utf-8"
    )

    if process.returncode != 0:
        raise RuntimeError(
            process.stderr or "PaddleOCR calistirilamadi."
        )

    output_lines = process.stdout.strip().splitlines()

    if not output_lines:
        raise RuntimeError("PaddleOCR bos sonuc dondurdu.")

    return json.loads(output_lines[-1])


def main():

    if not GROUND_TRUTH_FILE.exists():
        print("ground_truth.csv dosyasi bulunamadi!")
        return

    ground_truth = pd.read_csv(GROUND_TRUTH_FILE)

    # EasyOCR hazirla
    easy_reader = None

    try:
        easy_reader = easyocr.Reader(
            ["tr", "en"],
            gpu=False
        )
        print("EasyOCR hazir.")

    except Exception as e:
        print(f"EasyOCR baslatilamadi: {e}")

    results = []
    valid_rows = []

    # Gorselleri kontrol et
    for _, row in ground_truth.iterrows():
        image_path = SAMPLES_DIR / row["filename"]

        if image_path.exists():
            valid_rows.append((row, image_path))
        else:
            print(f"Gorsel bulunamadi: {row['filename']}")

    # PaddleOCR tum gorselleri ayri ortamda islesin
    paddle_results = {}

    try:
        image_paths = [image_path for _, image_path in valid_rows]
        paddle_results = run_paddleocr_batch(image_paths)
        print("PaddleOCR hazir ve calisti.")

    except Exception as e:
        print(f"PaddleOCR hatasi: {e}")

    # Her gorseli isle
    for row, image_path in valid_rows:

        filename = row["filename"]
        expected_text = row["ground_truth"]

        print(f"\nIsleniyor: {filename}")

        # Tesseract
        try:
            predicted_text = run_tesseract(image_path)

            cer = calculate_cer(expected_text, predicted_text)
            wer = calculate_wer(expected_text, predicted_text)

            results.append({
                "filename": filename,
                "engine": "Tesseract",
                "ground_truth": expected_text,
                "prediction": predicted_text,
                "CER": cer,
                "WER": wer
            })

            print(f"Tesseract CER: {cer:.4f} | WER: {wer:.4f}")

        except Exception as e:
            print(f"Tesseract hatasi: {e}")

        # EasyOCR
        if easy_reader is not None:
            try:
                predicted_text = run_easyocr(
                    easy_reader,
                    image_path
                )

                cer = calculate_cer(expected_text, predicted_text)
                wer = calculate_wer(expected_text, predicted_text)

                results.append({
                    "filename": filename,
                    "engine": "EasyOCR",
                    "ground_truth": expected_text,
                    "prediction": predicted_text,
                    "CER": cer,
                    "WER": wer
                })

                print(f"EasyOCR CER: {cer:.4f} | WER: {wer:.4f}")

            except Exception as e:
                print(f"EasyOCR hatasi: {e}")

        # PaddleOCR
        paddle_data = paddle_results.get(str(image_path), {})

        if paddle_data and not paddle_data.get("error"):
            try:
                predicted_text = paddle_data["prediction"]

                cer = calculate_cer(expected_text, predicted_text)
                wer = calculate_wer(expected_text, predicted_text)

                results.append({
                    "filename": filename,
                    "engine": "PaddleOCR",
                    "ground_truth": expected_text,
                    "prediction": predicted_text,
                    "CER": cer,
                    "WER": wer
                })

                print(f"PaddleOCR CER: {cer:.4f} | WER: {wer:.4f}")

            except Exception as e:
                print(f"PaddleOCR sonuc hatasi: {e}")

        elif paddle_data.get("error"):
            print(f"PaddleOCR gorsel hatasi: {paddle_data['error']}")

    # Sonuclari kaydet
    if results:
        results_df = pd.DataFrame(results)

        results_df.to_csv(
            RESULTS_FILE,
            index=False,
            encoding="utf-8-sig"
        )

        print("\nSonuclar kaydedildi:", RESULTS_FILE)

        summary = results_df.groupby("engine")[
            ["CER", "WER"]
        ].mean()

        print("\n--- OCR KARSILASTIRMA SONUCLARI ---")
        print(summary)

        best_engine = summary["CER"].idxmin()

        print("\nEn iyi OCR motoru:", best_engine)
        print("En dusuk CER:", summary.loc[best_engine, "CER"])

    else:
        print("Hicbir OCR motorundan sonuc alinamadi.")


if __name__ == "__main__":
    main()

