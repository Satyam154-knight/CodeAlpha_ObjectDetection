
import cv2
import time
from collections import Counter
from ultralytics import YOLO

# Load pretrained AI model
model = YOLO("yolo11n.pt")

print("=" * 45)
print("VisionTrack AI")
print("Real-Time Object Detection and Tracking")
print("=" * 45)

print("1. Webcam Detection")
print("2. Video File Detection")

choice = input("Select option (1 or 2): ").strip()

if choice == "1":
    source = 0

elif choice == "2":
    source = input("Enter video file path: ").strip('"')

else:
    print("Invalid option.")
    exit()

cap = cv2.VideoCapture(source)

if not cap.isOpened():
    print("Error: Unable to open video source.")
    exit()

previous_time = time.perf_counter()

try:
    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break

        # Detect and track objects
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.4,
            imgsz=640,
            verbose=False
        )

        result = results[0]

        # Draw bounding boxes, labels and IDs
        annotated_frame = result.plot()

        # Count detected objects
        counts = Counter()

        if result.boxes is not None:
            for class_id in result.boxes.cls.tolist():
                name = model.names[int(class_id)]
                counts[name] += 1

        total_objects = sum(counts.values())

        # Calculate FPS
        current_time = time.perf_counter()

        fps = 1 / max(
            current_time - previous_time, 0.000001
        )

        previous_time = current_time

        # Dashboard background
        cv2.rectangle(
            annotated_frame,
            (0, 0),
            (annotated_frame.shape[1], 95),
            (25, 25, 25),
            -1
        )

        cv2.putText(
            annotated_frame,
            "VisionTrack AI | CodeAlpha",
            (15, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Objects: {total_objects} | FPS: {fps:.1f}",
            (15, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            "Press Q to exit",
            (15, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        # Display individual object counts
        y = 125

        for name, count in counts.most_common(8):

            cv2.putText(
                annotated_frame,
                f"{name}: {count}",
                (15, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

            y += 25

        # Display final output
        cv2.imshow(
            "VisionTrack AI - Pavnesh Yadav",
            annotated_frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("Detection completed successfully.")
