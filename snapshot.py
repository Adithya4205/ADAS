"""Use the detector's actual display renderer on a supplied still."""
import argparse
import cv2
from drowsy import NeuroDriveProDetector
if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("photo")
    p.add_argument("output",nargs="?",default="dashboard.png")
    args=p.parse_args()
    camera_frame=cv2.imread(args.photo)
    if camera_frame is None: p.error("Provide a readable image.")
    detector=NeuroDriveProDetector(silent=True)
    screen=detector.process_frame(camera_frame)
    if not cv2.imwrite(args.output,screen): raise OSError(args.output)
    print("Face detected:",bool(detector.ear_history))
    if detector.ear_history: print("EAR, MAR:", detector.ear_history[-1], detector.mar_history[-1])
