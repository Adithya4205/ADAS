"""Exercise the real predictor and the threshold branch without the webcam."""
import sys
import cv2
from drowsy import NeuroDriveProDetector

def test(path):
    image = cv2.imread(path)
    if image is None: raise ValueError("Pass a clear portrait as the argument")
    d = NeuroDriveProDetector(silent=True)
    screen = d.process_frame(image.copy())
    assert screen.shape == (610,1080,3) and len(d.ear_history)==1
    landmarks = d.last_face_landmarks
    # Reuse the detected landmarks and simulate sustained closure to test the counter.
    from types import SimpleNamespace
    d.detector = lambda _: [SimpleNamespace(area=lambda:1)]
    d.predictor = lambda *_: landmarks
    d.calculate_ear = lambda _: 0.1
    d.eye_counter = 0
    for _ in range(19): d.process_frame(image.copy())
    assert not d.drowsy_alert
    d.process_frame(image.copy())
    assert d.drowsy_alert
    d.calculate_ear = lambda _: 0.4
    d.process_frame(image.copy())
    assert not d.drowsy_alert and d.eye_counter==0
    print("PASS: real landmarks, simulated 19/20-frame boundary and reset")
if __name__=="__main__": test(sys.argv[1])
