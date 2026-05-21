"""
IA de Reconhecimento de Gestos com a Mão
Versão profissional para o desafio Hands-on.

Requisitos:
- keras_Model.h5
- labels.txt

Controles:
- Q: sair
- S: salvar captura
- R: reiniciar suavização
"""

from __future__ import annotations

import csv
import os
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    from tensorflow.keras.models import load_model
except Exception as exc:
    print("\n[ERRO] TensorFlow/Keras não foi importado corretamente.")
    print("Instale as dependências com: pip install -r requirements.txt")
    print(f"Detalhe técnico: {exc}")
    sys.exit(1)


MODEL_PATH = Path("keras_Model.h5")
LABELS_PATH = Path("labels.txt")

CAPTURE_DIR = Path("capturas")
RESULTS_DIR = Path("resultados")

IMAGE_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.75
SMOOTHING_WINDOW = 12
LOG_INTERVAL_SECONDS = 1.0


def ensure_project_folders() -> None:
    """Cria as pastas usadas pelo projeto."""
    CAPTURE_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)


def validate_required_files() -> None:
    """Confere se os arquivos exportados do Teachable Machine estão presentes."""
    missing_files = []

    if not MODEL_PATH.exists():
        missing_files.append(str(MODEL_PATH))

    if not LABELS_PATH.exists():
        missing_files.append(str(LABELS_PATH))

    if missing_files:
        print("\n[ARQUIVOS AUSENTES]")
        print("Coloque os arquivos exportados do Teachable Machine na pasta principal:")
        for file_name in missing_files:
            print(f" - {file_name}")
        print("\nNo Teachable Machine:")
        print("Export Model > TensorFlow > Download my model")
        sys.exit(1)


def load_labels(path: Path) -> List[str]:
    """
    Lê o labels.txt do Teachable Machine.

    O Teachable Machine costuma gerar linhas assim:
    0 Curtir
    1 Pare
    2 Tchau

    Esta função remove o número inicial quando existir.
    """
    labels = []

    with path.open("r", encoding="utf-8") as file:
        for raw_line in file.readlines():
            line = raw_line.strip()

            if not line:
                continue

            parts = line.split(" ", 1)

            if len(parts) == 2 and parts[0].isdigit():
                labels.append(parts[1].strip())
            else:
                labels.append(line)

    if not labels:
        raise ValueError("O arquivo labels.txt está vazio.")

    return labels


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """
    Converte o frame da webcam para o formato esperado pelo modelo:
    - RGB
    - 224x224
    - normalizado entre -1 e 1
    - batch com shape (1, 224, 224, 3)
    """
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb_frame).convert("RGB")

    image = ImageOps.fit(image, IMAGE_SIZE, Image.Resampling.LANCZOS)
    image_array = np.asarray(image)

    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1

    data = np.ndarray(shape=(1, IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.float32)
    data[0] = normalized_image_array

    return data


def predict_gesture(
    model,
    labels: List[str],
    frame: np.ndarray,
    prediction_history: deque,
) -> Tuple[str, float, np.ndarray]:
    """
    Faz a predição e aplica suavização pela média das últimas predições.

    Isso reduz oscilações como:
    Curtir -> Pare -> Curtir -> Tchau
    quando a mão está se mexendo.
    """
    data = preprocess_frame(frame)

    # Linha principal do reconhecimento:
    prediction = model.predict(data, verbose=0)[0]

    prediction_history.append(prediction)
    smoothed_prediction = np.mean(np.array(prediction_history), axis=0)

    index = int(np.argmax(smoothed_prediction))
    confidence = float(smoothed_prediction[index])

    if confidence < CONFIDENCE_THRESHOLD:
        return "Analisando...", confidence, smoothed_prediction

    return labels[index], confidence, smoothed_prediction


def draw_hud(
    frame: np.ndarray,
    gesture: str,
    confidence: float,
    labels: List[str],
    probabilities: np.ndarray,
) -> np.ndarray:
    """Desenha a interface visual sobre a webcam."""
    height, width = frame.shape[:2]

    overlay = frame.copy()

    # Faixa superior
    cv2.rectangle(overlay, (0, 0), (width, 115), (10, 10, 10), -1)
    frame = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0)

    status_color = (0, 255, 120) if confidence >= CONFIDENCE_THRESHOLD else (0, 180, 255)

    cv2.putText(
        frame,
        "IA DE GESTOS - Teachable Machine + Python",
        (24, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"Gesto: {gesture}",
        (24, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        status_color,
        3,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"Confianca: {confidence * 100:.1f}%",
        (24, 106),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )

    # Painel lateral com probabilidades
    panel_x = max(width - 310, 10)
    panel_y = 140
    panel_w = 285
    line_h = 38

    cv2.rectangle(
        frame,
        (panel_x - 14, panel_y - 35),
        (panel_x + panel_w, panel_y + line_h * len(labels) + 25),
        (10, 10, 10),
        -1,
    )

    cv2.putText(
        frame,
        "Probabilidades",
        (panel_x, panel_y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    for idx, label in enumerate(labels):
        probability = float(probabilities[idx]) if idx < len(probabilities) else 0.0
        y = panel_y + idx * line_h + 24

        cv2.putText(
            frame,
            f"{label}: {probability * 100:5.1f}%",
            (panel_x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (230, 230, 230),
            2,
            cv2.LINE_AA,
        )

        bar_x = panel_x
        bar_y = y + 9
        bar_w = int((panel_w - 20) * probability)

        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + panel_w - 20, bar_y + 8), (60, 60, 60), -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 8), (0, 255, 120), -1)

    # Rodapé
    cv2.putText(
        frame,
        "Q: sair | S: salvar print | R: reiniciar suavizacao",
        (24, height - 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )

    return frame


def create_csv_logger() -> Tuple[Path, object, csv.writer]:
    """Cria um arquivo CSV para registrar as predições."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = RESULTS_DIR / f"predicoes_{timestamp}.csv"

    file = csv_path.open("w", newline="", encoding="utf-8")
    writer = csv.writer(file)
    writer.writerow(["timestamp", "gesture", "confidence"])

    return csv_path, file, writer


def open_camera() -> cv2.VideoCapture:
    """Abre a webcam com fallback para diferentes ambientes."""
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("\n[ERRO] Não foi possível acessar a webcam.")
        print("Verifique se a câmera está conectada e liberada para uso.")
        sys.exit(1)

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    return camera


def main() -> None:
    ensure_project_folders()
    validate_required_files()

    print("[INFO] Carregando modelo...")
    model = load_model(str(MODEL_PATH), compile=False)

    labels = load_labels(LABELS_PATH)
    print(f"[INFO] Classes carregadas: {', '.join(labels)}")

    camera = open_camera()
    prediction_history = deque(maxlen=SMOOTHING_WINDOW)

    csv_path, csv_file, csv_writer = create_csv_logger()
    print(f"[INFO] Log das predições: {csv_path}")

    last_log_time = 0.0

    try:
        while True:
            ok, frame = camera.read()

            if not ok:
                print("[AVISO] Falha ao ler frame da webcam.")
                continue

            frame = cv2.flip(frame, 1)

            gesture, confidence, probabilities = predict_gesture(
                model=model,
                labels=labels,
                frame=frame,
                prediction_history=prediction_history,
            )

            frame = draw_hud(
                frame=frame,
                gesture=gesture,
                confidence=confidence,
                labels=labels,
                probabilities=probabilities,
            )

            now = time.time()
            if now - last_log_time >= LOG_INTERVAL_SECONDS:
                csv_writer.writerow([
                    datetime.now().isoformat(timespec="seconds"),
                    gesture,
                    f"{confidence:.4f}",
                ])
                csv_file.flush()
                last_log_time = now

            cv2.imshow("IA de Gestos - Webcam", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("s"):
                capture_name = CAPTURE_DIR / f"captura_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(capture_name), frame)
                print(f"[INFO] Captura salva: {capture_name}")

            if key == ord("r"):
                prediction_history.clear()
                print("[INFO] Suavização reiniciada.")

    finally:
        csv_file.close()
        camera.release()
        cv2.destroyAllWindows()
        print("[INFO] Programa encerrado com segurança.")


if __name__ == "__main__":
    main()
