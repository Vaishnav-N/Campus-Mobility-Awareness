"""List the cameras this computer can open, with the picture size each one gives."""
import cv2

for index in range(6):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        continue
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    ok, frame = cap.read()
    size = f"{frame.shape[1]}x{frame.shape[0]}" if ok else "no picture"
    print(f"camera {index}: {size}")
    cap.release()
