import cv2
import time
from pathlib import Path
from flask import Flask, Response

app = Flask(__name__)

FRAMES_DIR = Path("frames")
DISPLAY_TIME = 50
FPS = 1

# Number appearance
FONT_SCALE = 0.7
FONT_THICKNESS = 2
MARGIN = 15

# Load images in alphabetical order
image_paths = sorted(
    p for p in FRAMES_DIR.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
)

frames = []

for index, path in enumerate(image_paths, start=1):
    image = cv2.imread(str(path))

    if image is None:
        continue

    # Image identification number
    text = str(path)

    font = cv2.FONT_HERSHEY_SIMPLEX

    (text_width, text_height), _ = cv2.getTextSize(
        text, font, FONT_SCALE, FONT_THICKNESS
    )

    # Top-right position
    x = image.shape[1] - text_width - MARGIN
    y = text_height + MARGIN

    # Black outline
    cv2.putText(
        image, text, (x, y),
        font, FONT_SCALE,
        (0, 0, 0),
        FONT_THICKNESS + 2,
        cv2.LINE_AA
    )

    # White number
    cv2.putText(
        image, text, (x, y),
        font, FONT_SCALE,
        (255, 255, 255),
        FONT_THICKNESS,
        cv2.LINE_AA
    )

    # Encode image
    success, encoded = cv2.imencode(
        ".jpg", image,
        [cv2.IMWRITE_JPEG_QUALITY, 90]
    )

    if success:
        frames.append(encoded.tobytes())
        print(f"Image {index}: {path.name}")

if not frames:
    raise RuntimeError("No valid images found in frames/")

START_TIME = time.monotonic()


def generate_frames():
    while True:
        elapsed = time.monotonic() - START_TIME

        index = int(elapsed / DISPLAY_TIME) % len(frames)

        frame = frames[index]

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n"
            + frame + b"\r\n"
        )

        time.sleep(1 / FPS)


@app.route("/video.mjpg")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


if __name__ == "__main__":
    print(f"Images loaded: {len(frames)}")
    print(f"Loop duration: {len(frames) * DISPLAY_TIME} seconds")

    app.run(
        host="0.0.0.0",
        port=8081,
        threaded=True,
        debug=False
    )
