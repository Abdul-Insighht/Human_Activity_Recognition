# Human Activity Recognition (1D CNN + TFLite + Flutter Edge App)

End-to-end **Human Activity Recognition (HAR)** pipeline that collects 6-axis mobile IMU sensor sessions, applies 20x time-series augmentation, trains a **1D Convolutional Neural Network (1D CNN)**, quantizes it to **TensorFlow Lite (`model.tflite`)**, and deploys real-time on-device inference inside a **Flutter** mobile app (`APP/`).

## Overview
Smartphone accelerometers and gyroscopes generate high-frequency 6-channel motion signals. This repository provides both the **offline Python training & quantization pipeline (`model/`)** and the **on-device Flutter mobile application (`APP/`)** for classifying four core physical activities (**Sitting, Jumping, Walking, Running**) without requiring cloud inference.

## Key Features
- **6-Axis IMU Windowing (`(300, 6)`)**: Processes 300-sample windows across 6 sensor channels (3-axis accelerometer + 3-axis gyroscope) with per-sample max-abs normalization.
- **20x Time-Series Data Augmentation (`model/prepare.py`)**: Synthesizes 20 augmented variants per session using Gaussian noise ($\sigma=0.03$), amplitude scaling ($0.9\text{–}1.1$), linear time-warping ($0.95\text{–}1.05$), and 2D accelerometer rotation ($\pm 0.1\text{ rad}$), followed by class balancing.
- **Lightweight Edge Deployment (`model/convert.py`)**: Compresses the trained Keras model (`~14.8 MB` `.keras`) into a quantized **`1.25 MB` `model.tflite`** using `tf.lite.Optimize.DEFAULT`.
- **On-Device Flutter Integration (`APP/`)**: Uses `sensors_plus`, `tflite_flutter`, `wakelock_plus`, and `permission_handler` (`APP/pubspec.yaml`) to stream live device sensors and classify activities offline.

## System Pipeline
```mermaid
flowchart LR
  A["Raw IMU CSV Sessions (300x6)"] --> B["merge_data.py / prepare.py (20x Augmentation + Balancing)"]
  B --> C["my_data.npz (80/20 Stratified Split)"]
  C --> D["train.py (3-Block 1D CNN + BatchNorm + Dropout)"]
  D --> E["best_model.keras / my_activity_model.keras"]
  E --> F["convert.py (TFLite Dynamic Quantization)"]
  F --> G["model.tflite (1.25 MB)"]
  G --> H["Flutter App (APP/ with tflite_flutter + sensors_plus)"]
```

## Model Architecture & Training (`model/train.py`)
- **Architecture**: Sequential **1D CNN** (`Conv1D(64, k=5)` -> `BatchNorm` -> `MaxPool1D(2)` -> `Dropout(0.3)` -> `Conv1D(128, k=5)` -> `BatchNorm` -> `MaxPool1D(2)` -> `Dropout(0.3)` -> `Conv1D(256, k=3)` -> `BatchNorm` -> `MaxPool1D(2)` -> `Dropout(0.3)` -> `Flatten` -> `Dense(128)` -> `Dropout(0.4)` -> `Dense(4, softmax)`).
- **Classes**: `sit` (`0`), `jum` (`8`), `walk` (`11`), `run` (`14`).
- **Training Setup**: `Adam(lr=0.0005)`, `categorical_crossentropy`, `batch_size=64`, `epochs=100`, `validation_split=0.2`, `EarlyStopping(patience=60)`, `ModelCheckpoint(monitor='val_accuracy')`.

## Results
Training curves are saved in [`./model/training_history.png`](./model/training_history.png). Exact test-set accuracy and confusion matrix values are printed to stdout during `train.py` execution and are not saved to a separate log file in the repository.

![Training History](./model/training_history.png)

## Project Structure
```
Human_Activity_Recognition/
├── APP/
│   ├── pubspec.yaml              # Flutter dependencies (tflite_flutter, sensors_plus, wakelock_plus)
│   └── ...                       # Flutter mobile application source
└── model/
    ├── merge_data.py             # Combines raw session CSVs into my_activity_data.csv
    ├── prepare.py                # 20x time-series augmentation, balancing, and train/test split (my_data.npz)
    ├── train.py                  # 1D CNN training, evaluation, confusion matrix, and training_history.png
    ├── convert.py                # Quantizes best_model.keras -> model.tflite and runs smoke inference
    ├── my_activity_data.csv      # Combined IMU dataset (~4.25 MB)
    ├── best_model.keras          # Best validation-accuracy Keras checkpoint
    ├── my_activity_model.keras   # Final saved Keras model
    ├── model.tflite              # Quantized TFLite model for Flutter (~1.25 MB)
    └── training_history.png      # Accuracy & loss curves
```

## Tech Stack
Python · TensorFlow / Keras · TensorFlow Lite · NumPy · Pandas · Scikit-learn · Matplotlib · Flutter · `tflite_flutter` · `sensors_plus`

## Installation & Usage
### 1. Train & Quantize Model (`model/`)
```bash
git clone https://github.com/Abdul-Insighht/Human_Activity_Recognition.git
cd Human_Activity_Recognition/model
pip install tensorflow numpy pandas scikit-learn matplotlib
# Note: update csv_path in prepare.py if regenerating my_data.npz from raw session CSVs
python prepare.py
python train.py
python convert.py
```

### 2. Run Flutter Mobile App (`APP/`)
```bash
cd ../APP
flutter pub get
flutter run
```

## Limitations & Future Work
- `prepare.py` performs `train_test_split` *after* 20x session augmentation, which can place augmented variants of the same recording session in both train and test sets; splitting by session ID before augmentation is recommended for strict generalization evaluation.
- Update the hardcoded Windows CSV path in `model/prepare.py` and `model/merge_data.py` before re-running data preparation on a new machine.

## Author
**Hafiz Abdul Rehman** — [GitHub](https://github.com/Abdul-Insighht) · [LinkedIn](https://www.linkedin.com/in/hafiz-abdul-rehman-9990ab329/)

## License
Licensed under the **MIT License** ([`LICENSE`](./LICENSE)).
