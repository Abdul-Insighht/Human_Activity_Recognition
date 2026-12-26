# Human Activity Recognition — On-Device 1D CNN & Flutter Mobile App

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow Lite](https://img.shields.io/badge/Edge-TFLite%20(1.25%20MB)-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/lite)
[![Flutter](https://img.shields.io/badge/Mobile-Flutter%20App-02569B?logo=flutter&logoColor=white)](./APP)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)


End-to-end **Human Activity Recognition (HAR)** system that transforms 6-axis smartphone IMU sensor streams into real-time activity predictions (**Sitting, Jumping, Walking, Running**) using a **1D Convolutional Neural Network**, **TensorFlow Lite dynamic quantization**, and a **Flutter** mobile application.

## Overview
Wearable and smartphone inertial sensors generate high-frequency motion signals that are challenging to classify reliably on resource-constrained mobile devices. This project provides a complete pipeline from multi-session IMU data augmentation and 1D-CNN training to `1.25 MB` TFLite model quantization and offline mobile inference.

## Key Features
- **6-Axis Inertial Windowing**: Processes 300-sample temporal windows across 6 sensor channels (3-axis accelerometer + 3-axis gyroscope) with per-sample max-absolute normalization.
- **20x Time-Series Augmentation**: Synthesizes diverse training sessions via Gaussian jitter ($\sigma = 0.03$), random amplitude scaling ($0.9\text{–}1.1$), linear time-warping ($0.95\text{–}1.05$), and 2D accelerometer rotation ($\pm 0.1\text{ rad}$), followed by strict class balancing.
- **Edge-Optimized Quantization**: Compresses the trained Keras model (`~14.8 MB`) into a lightweight **`1.25 MB` TensorFlow Lite model** using default dynamic-range quantization.
- **Offline Mobile Inference**: Streams live device accelerometer/gyroscope readings in Flutter and runs local TFLite classification with wake-lock support and zero cloud latency.

## System Pipeline
```mermaid
flowchart LR
  A["6-Axis IMU Sensor Sessions"] --> B["20x Time-Series Augmentation & Class Balancing"]
  B --> C["Stratified 80/20 Dataset Split"]
  C --> D["3-Block 1D CNN Training"]
  D --> E["Keras Model Checkpoint"]
  E --> F["TFLite Dynamic Quantization"]
  F --> G["On-Device Flutter Inference"]
```

## Model Architecture & Training
- **Network**: 3-stage 1D Convolutional backbone (`64` -> `128` -> `256` filters, kernel sizes `5, 5, 3`) with `BatchNormalization`, `MaxPooling1D`, and `Dropout(0.3)` per block, followed by `Dense(128)` (`Dropout(0.4)`) and a 4-way `Softmax` classifier.
- **Target Classes**: `Sitting`, `Jumping`, `Walking`, `Running`.
- **Optimization**: `Adam` (`lr = 0.0005`), categorical cross-entropy loss, batch size `64`, up to `100` epochs with `EarlyStopping` (`patience = 60`) and best-validation-accuracy checkpointing.

## Results
Training and validation accuracy/loss curves are recorded in the repository below. Final test-set accuracy and confusion matrices are printed during evaluation runs.

![Training History](./model/training_history.png)

## Project Structure
```
Human_Activity_Recognition/
├── APP/
│   ├── pubspec.yaml              # Flutter dependencies (tflite_flutter, sensors_plus, wakelock_plus)
│   └── ...                       # Flutter mobile application source
└── model/
    ├── merge_data.py             # Combines raw session CSVs into a unified dataset
    ├── prepare.py                # 20x time-series augmentation, balancing, and train/test split
    ├── train.py                  # 1D CNN training, confusion matrix evaluation, and curve plotting
    ├── convert.py                # Quantizes Keras checkpoint to TFLite and verifies inference
    ├── my_activity_data.csv      # Combined IMU dataset (~4.25 MB)
    ├── best_model.keras          # Best validation-accuracy Keras checkpoint
    ├── my_activity_model.keras   # Final saved Keras model
    ├── model.tflite              # Quantized TFLite model (~1.25 MB)
    └── training_history.png      # Accuracy & loss curves
```

## Tech Stack
Python · TensorFlow / Keras · TensorFlow Lite · NumPy · Pandas · Scikit-learn · Matplotlib · Flutter (`tflite_flutter`, `sensors_plus`)

## Installation & Usage
```bash
git clone https://github.com/Abdul-Insighht/Human_Activity_Recognition.git
cd Human_Activity_Recognition/model
pip install tensorflow numpy pandas scikit-learn matplotlib
python prepare.py
python train.py
python convert.py

# Run the Flutter mobile app
cd ../APP
flutter pub get
flutter run
```

## Limitations & Future Work
- Session augmentation is currently applied prior to the train/test split; splitting by recording session ID before augmentation will ensure stricter subject-independent evaluation.

## Author
**Hafiz Abdul Rehman** — [GitHub](https://github.com/Abdul-Insighht) · [LinkedIn](https://www.linkedin.com/in/hafiz-abdul-rehman-9990ab329/)

## License
Licensed under the **MIT License** ([`LICENSE`](./LICENSE)).
