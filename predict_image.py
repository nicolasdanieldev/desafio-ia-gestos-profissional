"""
Teste do modelo com uma imagem salva no computador.

Uso:
python predict_image.py caminho/da/imagem.png
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model


MODEL_PATH = Path("keras_Model.h5")
LABELS_PATH = Path("labels.txt")
IMAGE_SIZE = (224, 224)


def load_labels(path: Path) -> List[str]:
    labels = []

    with path.open("r", encoding="utf-8") as file:
        for raw_line in file.readlines():
            line = raw_line.strip()

            if not line:
                continue

            parts = line.split(" ", 1)
            labels.append(parts[1].strip() if len(parts) == 2 and parts[0].isdigit() else line)

    return labels


def preprocess_image(image_path: Path) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    image = ImageOps.fit(image, IMAGE_SIZE, Image.Resampling.LANCZOS)

    image_array = np.asarray(image)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1

    data = np.ndarray(shape=(1, IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.float32)
    data[0] = normalized_image_array

    return data


def main() -> None:
    if len(sys.argv) < 2:
        print("Uso: python predict_image.py caminho/da/imagem.png")
        sys.exit(1)

    image_path = Path(sys.argv[1])

    if not image_path.exists():
        print(f"Imagem não encontrada: {image_path}")
        sys.exit(1)

    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        print("Coloque keras_Model.h5 e labels.txt na pasta principal.")
        sys.exit(1)

    model = load_model(str(MODEL_PATH), compile=False)
    labels = load_labels(LABELS_PATH)

    data = preprocess_image(image_path)

    # Linha responsável por executar o reconhecimento:
    prediction = model.predict(data, verbose=0)[0]

    index = int(np.argmax(prediction))
    class_name = labels[index]
    confidence_score = float(prediction[index])

    print(f"Classe: {class_name}")
    print(f"Confiança: {confidence_score * 100:.2f}%")

    print("\nProbabilidades:")
    for label, probability in zip(labels, prediction):
        print(f"- {label}: {float(probability) * 100:.2f}%")


if __name__ == "__main__":
    main()
