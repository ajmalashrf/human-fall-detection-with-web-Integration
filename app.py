from __future__ import annotations

import os
from functools import wraps

import cv2
import numpy as np
from flask import (
    Flask,
    Response,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.utils import secure_filename


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-change-me")

# Demo credential (replace with DB in production)
DEMO_USER = {
    "username": os.environ.get("APP_USERNAME", "admin"),
    "password": os.environ.get("APP_PASSWORD", "admin123"),
}


def login_required(view_func):
    @wraps(view_func)
    def wrapper(*args, **kwargs):
        if "user" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    return wrapper


def detect_fall_from_frame(frame: np.ndarray) -> tuple[str, float]:
    """
    Very lightweight heuristic:
    - find the biggest foreground contour
    - compare bounding box width/height
    A wide body posture is considered a potential fall.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return "No Person Detected", 0.0

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 1200:
        return "No Person Detected", 0.0

    x, y, w, h = cv2.boundingRect(largest)
    ratio = w / (h + 1e-6)

    # Heuristic confidence
    confidence = min(max((ratio - 0.8) / 0.8, 0.0), 1.0)
    if ratio > 1.2:
        return "Fall Detected", float(confidence)
    return "Normal Activity", 1.0 - float(confidence)


def process_uploaded_image(file_path: str) -> tuple[str, float, str]:
    frame = cv2.imread(file_path)
    if frame is None:
        return "Invalid Image", 0.0, ""

    label, confidence = detect_fall_from_frame(frame)

    color = (0, 0, 255) if label == "Fall Detected" else (0, 180, 0)
    cv2.putText(
        frame,
        f"{label} ({confidence * 100:.1f}%)",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2,
        cv2.LINE_AA,
    )

    output_name = f"result_{os.path.basename(file_path)}"
    output_path = os.path.join(UPLOAD_DIR, output_name)
    cv2.imwrite(output_path, frame)
    return label, confidence, output_name


def webcam_stream():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            label, confidence = detect_fall_from_frame(frame)
            color = (0, 0, 255) if label == "Fall Detected" else (0, 180, 0)
            cv2.putText(
                frame,
                f"{label} ({confidence * 100:.1f}%)",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                2,
                cv2.LINE_AA,
            )

            ret, buffer = cv2.imencode(".jpg", frame)
            if not ret:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
    finally:
        cap.release()


@app.route("/")
def index():
    if "user" in session:
        return redirect(url_for("home"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        if username == DEMO_USER["username"] and password == DEMO_USER["password"]:
            session["user"] = username
            flash("Login successful.", "success")
            return redirect(url_for("home"))

        flash("Invalid username or password.", "danger")

    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


@app.route("/home")
@login_required
def home():
    return render_template("home.html")


@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    result = None
    confidence = None
    image_path = None

    if request.method == "POST":
        file = request.files.get("image")
        if not file or file.filename == "":
            flash("Please upload an image to run prediction.", "warning")
            return render_template("predict.html", result=result, confidence=confidence)

        filename = secure_filename(file.filename)
        upload_path = os.path.join(UPLOAD_DIR, filename)
        file.save(upload_path)

        result, confidence, output_name = process_uploaded_image(upload_path)
        image_path = url_for("uploaded_file", filename=output_name)

        if result == "Fall Detected":
            flash("Emergency Alert: A possible fall has been detected!", "danger")
        else:
            flash("Prediction complete.", "success")

    return render_template(
        "predict.html", result=result, confidence=confidence, image_path=image_path
    )


@app.route("/webcam")
@login_required
def webcam():
    return render_template("webcam.html")


@app.route("/video_feed")
@login_required
def video_feed():
    return Response(webcam_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/uploads/<path:filename>")
def uploaded_file(filename: str):
    return app.send_from_directory(UPLOAD_DIR, filename)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
