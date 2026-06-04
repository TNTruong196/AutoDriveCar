import argparse
import base64
from io import BytesIO
from pathlib import Path

import eventlet
import eventlet.wsgi
import numpy as np
import socketio
import torch
from flask import Flask
from PIL import Image

from model import AutoDrive
from utils import preprocess


MODEL_PATH = Path("models/best_model.pth")
MAX_SPEED = 25.0
MIN_SPEED = 10.0

speed_limit = MAX_SPEED

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AutoDrive().to(device)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Cannot find trained weights at {MODEL_PATH}")

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

sio = socketio.Server()
app = socketio.Middleware(sio, Flask(__name__))


def _decode_image(image_b64: str) -> np.ndarray:
    if image_b64.startswith("data:image"):
        image_b64 = image_b64.split(",", 1)[1]
    image = Image.open(BytesIO(base64.b64decode(image_b64)))
    return np.asarray(image)


def _predict_steering(frame: np.ndarray) -> float:
    frame = preprocess(frame)
    frame = frame.astype(np.float32) / 127.5 - 1.0
    frame = np.transpose(frame, (2, 0, 1))
    tensor = torch.from_numpy(frame).unsqueeze(0).to(device)

    with torch.inference_mode():
        return float(model(tensor).item())


def _compute_throttle(steering_angle: float, speed: float) -> float:
    global speed_limit
    if speed > speed_limit:
        speed_limit = MIN_SPEED
    else:
        speed_limit = MAX_SPEED

    throttle = 1.0 - steering_angle ** 2 - (speed / speed_limit) ** 2
    return float(max(0.0, min(1.0, throttle)))


def send_control(steering_angle: float, throttle: float) -> None:
    sio.emit(
        "steer",
        data={
            "steering_angle": str(steering_angle),
            "throttle": str(throttle),
        },
        skip_sid=True,
    )


@sio.on("telemetry")
def telemetry(sid, data):
    print(f"Telemetry received from {sid}: {list(data.keys()) if data else 'no data'}")
    if not data:
        send_control(0.0, 0.0)
        return

    current_steering_angle = float(data.get("steering_angle", 0.0))
    speed = float(data.get("speed", 0.0))
    image_b64 = data.get("image", "")
    if not image_b64:
        send_control(0.0, 0.0)
        return

    try:
        frame = _decode_image(image_b64)
        steering_angle = _predict_steering(frame)
        throttle = _compute_throttle(steering_angle, speed)
    except Exception as exc:
        print(f"Telemetry processing error: {exc}")
        send_control(0.0, 0.0)
        return

    print(
        f"current={current_steering_angle:.4f} steering={steering_angle:.4f} throttle={throttle:.4f} speed={speed:.2f}"
    )
    send_control(steering_angle, throttle)


@sio.on("connect")
def connect(sid, environ):
    print(f"Connected: {sid}")
    send_control(0.0, 0.0)


@sio.on("disconnect")
def disconnect(sid):
    print(f"Disconnected: {sid}")


def main():
    parser = argparse.ArgumentParser(description="Udacity self-driving simulator server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=4567)
    args = parser.parse_args()

    print(f"Starting server on http://{args.host}:{args.port}")
    listener = eventlet.listen((args.host, args.port))
    eventlet.wsgi.server(listener, app)


if __name__ == "__main__":
    main()