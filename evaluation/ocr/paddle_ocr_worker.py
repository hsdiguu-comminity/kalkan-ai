
import json
import sys

from paddleocr import PaddleOCR


def main():
    image_paths = sys.argv[1:]

    ocr = PaddleOCR(
        use_angle_cls=True,
        lang="latin",
        show_log=False
    )

    results = {}

    for image_path in image_paths:
        try:
            output = ocr.ocr(image_path, cls=True)

            texts = []

            if output and output[0]:
                for line in output[0]:
                    if line and len(line) >= 2:
                        texts.append(line[1][0])

            results[image_path] = {
                "prediction": " ".join(texts),
                "error": None
            }

        except Exception as e:
            results[image_path] = {
                "prediction": "",
                "error": str(e)
            }

    print(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
