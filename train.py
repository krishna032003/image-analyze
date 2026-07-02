import os
import pickle
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from features import extract_features

def scan_images(directory):
    """
    Scans the given directory for jpg, jpeg, and png images case-insensitively.
    """
    if not os.path.exists(directory):
        return []
    images = []
    for f in os.listdir(directory):
        if f.lower().endswith(('.jpg', '.png', '.jpeg')):
            images.append(os.path.join(directory, f))
    return sorted(images)

def main():
    # Define directories for training data
    real_dir = os.path.join("data", "real")
    screen_dir = os.path.join("data", "screen")

    # Load images
    real_images = scan_images(real_dir)
    screen_images = scan_images(screen_dir)

    # Print total number of images loaded per class before training for sanity checking
    print(f"Loaded {len(real_images)} real images (label 0) from {real_dir}")
    print(f"Loaded {len(screen_images)} screen images (label 1) from {screen_dir}")

    total_samples = len(real_images) + len(screen_images)
    if total_samples == 0:
        print("Error: No images found in data/real/ or data/screen/. Cannot train.")
        return

    # Extract features and build X and y
    print("Extracting features from images...")
    X = []
    y = []

    for img_path in real_images:
        try:
            features = extract_features(img_path)
            X.append(features)
            y.append(0)
        except Exception as e:
            print(f"Warning: Failed to extract features from {img_path}: {e}")

    for img_path in screen_images:
        try:
            features = extract_features(img_path)
            X.append(features)
            y.append(1)
        except Exception as e:
            print(f"Warning: Failed to extract features from {img_path}: {e}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    print(f"Dataset built successfully: X shape = {X.shape}, y shape = {y.shape}")

    # Fit a StandardScaler on X
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Setup StratifiedKFold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_accuracies = []

    # Run K-Fold CV
    print("\nRunning 5-fold Stratified Cross-Validation:")
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_scaled, y), 1):
        X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_train, y_train)

        y_prob = clf.predict_proba(X_val)[:, 1]
        preds = (y_prob >= 0.65).astype(np.int32)
        acc = np.mean(preds == y_val)
        fold_accuracies.append(acc)
        print(f"  Fold {fold} Accuracy: {acc:.4f}")

    # Print CV metrics
    print(f"\nCross-Validation Summary:")
    print(f"  Mean Accuracy: {np.mean(fold_accuracies):.4f}")
    print(f"  Std Dev: {np.std(fold_accuracies):.4f}")

    # Compute a final confusion matrix via cross_val_predict across all folds
    clf_cv = LogisticRegression(max_iter=1000)
    y_prob_cv = cross_val_predict(clf_cv, X_scaled, y, cv=skf, method='predict_proba')[:, 1]
    y_pred = (y_prob_cv >= 0.65).astype(np.int32)
    cm = confusion_matrix(y, y_pred)
    print("\nConfusion Matrix (computed via cross_val_predict across all folds):")
    print(cm)

    # Fit one final LogisticRegression on all data (scaled) for deployment
    print("\nFitting final LogisticRegression model on the entire dataset...")
    final_clf = LogisticRegression(max_iter=1000)
    final_clf.fit(X_scaled, y)

    # Save both scaler and model to model.pkl using pickle
    model_filepath = "model.pkl"
    model_data = {
        "scaler": scaler,
        "model": final_clf
    }
    with open(model_filepath, "wb") as f:
        pickle.dump(model_data, f)

    print(f"Fitted StandardScaler and LogisticRegression model saved to {model_filepath}")

if __name__ == "__main__":
    main()
