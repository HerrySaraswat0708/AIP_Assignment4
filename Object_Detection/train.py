from ultralytics import YOLO

def train_model():
    # Load model (pretrained)
    model = YOLO("yolov8n.pt")  # you can use yolov8s.pt for better performance

    # Train
    model.train(
        data="data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        name="vehicle_detector",
        device=0  # use 'cpu' if no GPU
    )

if __name__ == "__main__":
    train_model()