# Human Fall Detection with Web Integration

A Flask-based web application that demonstrates **AI-assisted human fall detection** with:
- Login authentication page
- Attractive home dashboard
- Prediction button for uploaded images
- Live webcam fall monitoring stream

## Features
- **Login Page** (`/login`) with session-based auth
- **Home Page** (`/home`) with project overview and action buttons
- **Prediction Module** (`/predict`) that analyzes uploaded images using OpenCV heuristic logic
- **Live Feed** (`/webcam`) to detect possible falls from webcam frames
- Flash alerts for fall and non-fall outcomes

## Demo Credentials
- Username: `admin`
- Password: `admin123`

> You can override credentials with environment variables `APP_USERNAME` and `APP_PASSWORD`.

## Project Structure
```
.
├── app.py
├── requirements.txt
├── static/
│   └── style.css
├── templates/
│   ├── base.html
│   ├── login.html
│   ├── home.html
│   ├── predict.html
│   └── webcam.html
└── uploads/
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open: `http://127.0.0.1:5000`

## How Detection Works
The current implementation uses a lightweight OpenCV heuristic:
1. Grayscale + blur + Otsu thresholding
2. Largest contour extraction
3. Bounding box ratio check (`width / height`)
4. Wide posture ⇒ **Fall Detected** (heuristic)

You can replace this with a trained model (e.g., LSTM/CNN/pose estimation pipeline) using dataset sources like Kaggle or UR Fall Detection.

## Deployment
- **Render**: deploy as a Python web service
- **Streamlit Cloud**: can be used if wrapping inference in Streamlit UI

## Notes
- Webcam streaming depends on host camera availability.
- For production: use hashed passwords + database auth.
