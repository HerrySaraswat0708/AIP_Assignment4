from ultralytics import YOLO

def evaluate_model():
    model = YOLO("runs/detect/vehicle_detector/weights/best.pt")

    metrics = model.val(data="data.yaml", split="test")

    print("\n===== Evaluation Results =====")
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")

if __name__ == "__main__":
    evaluate_model()