# Anti-Spoofing Screen Recapture Detector

This repository contains a lightweight, explainable machine learning pipeline designed to distinguish between **real physical photos** and **screen recaptures** (photos taken of phone or laptop screens).

---

## Technical Approach

We use a classical computer vision approach to extract key physical features from images, standardizing them to train a linear classifier. This prevents overfitting on small datasets and ensures latency is kept to a minimum.

### 1. Feature Extraction (17-Dimensional Descriptor)
* **2D FFT High-Frequency Energy:** Measures the energy in the high-frequency spectrum (excluding the low-frequency center) to capture periodic pixel grid lines and moiré artifacts.
* **Uniform Local Binary Patterns (LBP):** Computes a 10-bin histogram to analyze surface texture smoothness and backing structures.
* **Laplacian Variance:** Computes the variance of the Laplacian kernel to measure edge sharpness and defocus blur.
* **Shannon Entropy:** Measures intensity histogram distribution details.
* **Canny Edge Density:** Computes the percentage of high-frequency edge pixels.
* **Contrast & Brightness:** Captures Michelson contrast, brightness mean, and standard deviation.

### 2. Model
* **Scaler:** `StandardScaler`
* **Classifier:** `LogisticRegression` with a calibrated decision boundary of `0.65` to maximize precision and avoid false positives on real photos.

---

## Performance

* **Dataset:** 119 physical photos (55 real, 64 screen recaptures).
* **Validation Strategy:** 5-Fold Stratified Cross-Validation (Out-of-Fold predictions).
* **Mean CV Accuracy:** **`95.80%` (96%)**
* **Out-of-Fold Confusion Matrix:**
  ```text
  [[55  0]   <- Real photos (55 Correct, 0 False Positives)
   [ 5 59]]  <- Screen recaptures (59 Correct, 5 False Negatives)
  ```

---

## Installation & Setup

1. Install the required libraries:
   ```bash
   pip install opencv-python numpy scipy scikit-image scikit-learn
   ```

2. Structure your training dataset:
   ```text
   data/
   ├── real/
   │   ├── IMG_0001.jpg
   │   └── ...
   └── screen/
       ├── IMG_0002.jpg
       └── ...
   ```

---

## Usage

### 1. Train the Model
Run the training script to evaluate the pipeline with 5-fold cross-validation and save the fitted model:
```bash
python train.py
```
This fits the model on the full dataset and outputs `model.pkl`.

### 2. Run Predictions
Use the one-line predictor to get the spoof probability of an image:
```bash
python predict.py path_to_image.jpg
```
* Output is a float between `0.0` and `1.0`.
* A score $\ge 0.50$ indicates a screen recapture, and a score $< 0.50$ indicates a real photo.

### 3. Run the Live Webcam Demo
Open `index.html` in any modern web browser to access the camera and test anti-spoofing in real-time.
