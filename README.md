# NeuroDrive Pro · ADAS

A local driver-monitoring prototype built with Python, OpenCV, dlib and Streamlit. It tracks facial landmarks across frames to distinguish a brief blink from sustained eye closure. It also checks mouth opening and head direction.

<img width="1470" height="835" alt="detection" src="https://github.com/user-attachments/assets/7c125479-fc03-499b-96ed-9b06cd8dd76d" />


The screenshot shows the interface of the dashboard for the driver face detection.When you press the start detection system it open camera and detects you face.

## Run on macOS

Use Python 3.10 or 3.11 in a clean environment. Clone this repository including its existing 68-point landmark predictor. If you already have that file, you can also point the LANDMARK_MODEL environment variable at it.

```bash
git clone https://github.com/Adithya4205/ADAS.git
cd ADAS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run drowsy.py
```

Start with **Still image**. Upload a clear, front-facing test photograph to inspect the detected eye and mouth contours and download the dashboard. No camera or audio is used in that mode. Select **Live camera** only for a stationary demonstration. Stop the session before closing Streamlit.

## Test without a camera

Substitute the path to a portrait you have permission to use.

```bash
python snapshot.py portrait.jpg dashboard.png
python smoke.py portrait.jpg
```

The smoke test runs genuine face detection once. It then reuses those landmarks with controlled eye-ratio inputs to check the timing logic at 19 and 20 frames and the reset when eyes reopen. No test photograph is stored in the repository.

## How it works

- A frontal-face detector selects the largest face and the predictor estimates 68 landmarks.
- Distances between eyelid points give the eye aspect ratio. The rule-based branch compares it with a brightness-adjusted threshold for 20 consecutive frames. A separate counter tracks yawning.
- The OpenCV dashboard displays live ratios and counters. The Streamlit interface supports local training with labelled observations.
- Optional hand tracking requires a compatible MediaPipe release with the legacy solutions API and ENABLE_HANDS=1. It estimates a hand-to-ear gesture. It cannot establish phone use.
- Voice synthesis is off by default. ENABLE_VOICE=1 requests spoken prompts from gTTS. LOAD_LOCAL_MODEL=1 loads a locally trained pickle file. Never load a model from an untrusted source.

## Evaluation and limits

The still-image test and simulated timing boundary exercise the code. They provide no road accuracy or safety guarantee. A single frame cannot establish fatigue. Frame rate, occlusion, camera angle and lighting affect results. This academic prototype is for stationary demonstrations only. The supplied landmark predictor has its own licensing terms. Review the dlib and iBUG 300-W terms before any broader use.
