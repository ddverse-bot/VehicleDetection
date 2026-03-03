# VehicleDetection
# Vehicle Detection with YOLOv8 on UA-DETRAC Dataset

This repository demonstrates vehicle detection using the YOLOv8 object detection model trained on the UA-DETRAC dataset. The project includes steps for dataset download, model training, validation, and inference.

## Table of Contents
- [Project Overview](#project-overview)
- [Features](#features)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [License](#license)

## Project Overview
This project focuses on detecting various vehicle types (bus, car, truck, van) in traffic surveillance images using the state-of-the-art YOLOv8 architecture. The model is fine-tuned on a subset of the UA-DETRAC dataset, a challenging real-world dataset for vehicle detection.

## Features
- **Dataset Download**: Programmatically download the UA-DETRAC dataset from Roboflow.
- **YOLOv8 Model Training**: Fine-tune a pre-trained YOLOv8n model on the custom dataset.
- **Model Validation**: Evaluate the trained model's performance on validation and test sets.
- **Object Prediction**: Generate predictions on new images and visualize the bounding box detections.
- **Model Saving**: Save the fine-tuned model weights for future use.

## Dataset
The project utilizes a version of the **UA-DETRAC-10K** dataset, which is a large-scale dataset for vehicle detection and tracking in real-world traffic scenarios. It contains a diverse range of vehicle types under various weather and lighting conditions. For this project, a YOLOv8-compatible version of the dataset is downloaded via Roboflow.

**Classes:**
- bus
- car
- truck
- van

## Installation
To set up the project environment, you need to install the `roboflow` and `ultralytics` libraries:

```bash
pip install roboflow ultralytics -q
```

## Usage

### 1. Download the Dataset
First, you need to download the dataset using your Roboflow API key. Replace `"YOUR_ROBOFLOW_API_KEY"` with your actual key.

```python
from roboflow import Roboflow

rf = Roboflow(api_key="X5ZyKI8HWiuYbeOgvlof") # Replace with your actual API key

project = rf.workspace("rjacaac1").project("ua-detrac-dataset-10k")
dataset = project.version(1).download("yolov8")
```

### 2. Train the YOLOv8 Model
Initialize a YOLOv8n model and train it on the downloaded dataset. The `data.yaml` file in the dataset directory specifies the paths to the training, validation, and test images/labels.

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # Load a pre-trained YOLOv8n model

model.train(
    data="/content/UA-DETRAC-DATASET-10K-1/data.yaml",
    epochs=30,
    imgsz=640,
    batch=16,
    name="vehicle_detection_baseline"
)
```

### 3. Validate the Model
Evaluate the trained model on the validation and test sets.

```python
# Validate on the validation set
metrics_val = model.val()
print("Validation Metrics:", metrics_val)

# Load the best performing model weights for testing
model = YOLO("runs/detect/vehicle_detection_baseline/weights/best.pt")

# Validate on the test set
metrics_test = model.val(
    data="/content/UA-DETRAC-DATASET-10K-1/data.yaml",
    split="test"
)
print("Test Metrics:", metrics_test)
```

### 4. Make Predictions
Run inference on images from the validation or test set and save the results.

```python
model.predict(
    source="/content/UA-DETRAC-DATASET-10K-1/valid/images",
    save=True,
    conf=0.25 # Confidence threshold
)

# To view a sample prediction:
from IPython.display import Image
import os

results_path = "runs/detect/predict" # Or 'runs/detect/predict2' for the test set predictions
files = os.listdir(results_path)

# Display the first predicted image
Image(os.path.join(results_path, files[0]))
```

### 5. Save the Model
Save the fine-tuned model for future deployment or further training.

```python
model_save_path = "runs/detect/vehicle_detection_baseline/weights/fine_tuned_model.pt"
model.save(model_save_path)
print(f"Model saved to: {model_save_path}")
```

## Results
After 30 epochs of training, the YOLOv8n model achieved the following performance on the test set:

- **mAP50-95 (all classes):** 0.831
- **Precision (all classes):** 0.945
- **Recall (all classes):** 0.939

Individual class metrics on the test set:

| Class | Precision | Recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| bus   | 0.956     | 0.969  | 0.976 | 0.824    |
| car   | 0.950     | 0.941  | 0.981 | 0.814    |
| truck | 0.890     | 0.876  | 0.931 | 0.778    |
| van   | 0.982     | 0.970  | 0.994 | 0.905    |

Prediction images are saved in the `runs/detect/predict` and `runs/detect/predict2` directories.


