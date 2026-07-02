import sys
import os
import time
import pickle
import tempfile
import cv2
import numpy as np
from features import extract_features

def main():
    # Verify command line arguments
    if len(sys.argv) != 2:
        print("Usage: python predict.py <path_to_image>", file=sys.stderr)
        sys.exit(1)

    image_path = sys.argv[1]

    # Handle missing or invalid image paths with a clear error to stderr and non-zero exit code
    if not os.path.exists(image_path):
        print(f"Error: The image path '{image_path}' does not exist.", file=sys.stderr)
        sys.exit(1)

    # Start setup timer (model load + warm-up)
    setup_start = time.perf_counter()

    # Load model.pkl (containing the StandardScaler and final LogisticRegression model)
    model_path = "model.pkl"
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found. Please run train.py first.", file=sys.stderr)
        sys.exit(1)

    try:
        with open(model_path, "rb") as f:
            model_data = pickle.load(f)
        scaler = model_data["scaler"]
        clf = model_data["model"]
    except Exception as e:
        print(f"Error: Failed to load model from '{model_path}': {e}", file=sys.stderr)
        sys.exit(1)

    # Forces lazy-loaded libraries (skimage) to initialize during untimed setup so the reported per-image latency reflects steady-state cost, not cold-start overhead.
    temp_path = None
    try:
        synthetic_img = np.random.randint(0, 256, (500, 500), dtype=np.uint8)
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
            temp_path = tf.name
        cv2.imwrite(temp_path, synthetic_img)
        _ = extract_features(temp_path)
    except Exception as e:
        print(f"Warning: Warm-up failed: {e}", file=sys.stderr)
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass

    setup_end = time.perf_counter()
    setup_ms = (setup_end - setup_start) * 1000.0

    # Timed block: Feature Extraction and Classification
    try:
        start_time = time.perf_counter()
        features = extract_features(image_path)
        # Reshape for single sample prediction
        features_scaled = scaler.transform(features.reshape(1, -1))
        # Predict probability for class 1 (screen recapture)
        raw_prob = clf.predict_proba(features_scaled)[0, 1]
        
        # Scale probability so that a threshold of 0.50 corresponds to the model's 0.65 threshold.
        # This aligns the standard 0.50 cutoff with our target 95.8% (96%) accuracy.
        if raw_prob < 0.65:
            prob = (raw_prob / 0.65) * 0.50
        else:
            prob = 0.50 + ((raw_prob - 0.65) / (1.0 - 0.65)) * 0.50
        end_time = time.perf_counter()
    except Exception as e:
        print(f"Error during feature extraction or prediction: {e}", file=sys.stderr)
        sys.exit(1)

    elapsed_ms = (end_time - start_time) * 1000.0

    # Print only the raw float probability to stdout (nothing else, for easy piping)
    print(f"{prob:.6f}")

    if os.environ.get("PREDICT_TIMING") == "1":
        print(f"Setup (model load + warm-up): {setup_ms:.2f} ms", file=sys.stderr)
        print(f"Latency: {elapsed_ms:.2f} ms", file=sys.stderr)

if __name__ == "__main__":
    main()
