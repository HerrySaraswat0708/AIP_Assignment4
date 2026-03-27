import cv2
import os
from ultralytics import YOLO

def run_inference_on_real_world():
    model = YOLO("runs/detect/vehicle_detector/weights/best.pt")

    input_folder = "real_world_images"
    output_folder = "real_world_results"

    os.makedirs(output_folder, exist_ok=True)

    for img_name in os.listdir(input_folder):
        img_path = os.path.join(input_folder, img_name)

        results = model(img_path)

        # Plot predictions
        plotted = results[0].plot()

        save_path = os.path.join(output_folder, img_name)
        cv2.imwrite(save_path, plotted)

        print(f"Processed: {img_name}")

if __name__ == "__main__":
    run_inference_on_real_world()