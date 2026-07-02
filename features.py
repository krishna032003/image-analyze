import sys
import time
import cv2
import numpy as np
import scipy.stats
import scipy.fft
from skimage.feature import local_binary_pattern

DEBUG_TIMING = False

def extract_features(image_path):
    """
    Extracts a 17-dimensional feature vector from the image at the given path.
    The image is loaded, converted to grayscale, center-cropped to preserve aspect ratio,
    and resized to 500x500 pixels.

    Parameters:
        image_path (str): Path to the image file.

    Returns:
        np.ndarray: A 1-D float32 array of shape (17,) containing the extracted features.
    """
    # Load/Resize step timing
    t0 = time.perf_counter()

    # Load the image using OpenCV directly as grayscale
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Failed to load image at: {image_path}")

    # Center-crop the image to square to preserve aspect ratio, preventing stretching
    # and avoiding border artifacts that padding would introduce in FFT and edge detection.
    h, w = gray.shape
    min_dim = min(h, w)
    start_y = (h - min_dim) // 2
    start_x = (w - min_dim) // 2
    cropped = gray[start_y : start_y + min_dim, start_x : start_x + min_dim]

    # Resize to 500x500 pixels
    resized = cv2.resize(cropped, (500, 500), interpolation=cv2.INTER_LINEAR)
    t_load_resize = (time.perf_counter() - t0) * 1000.0

    features = np.zeros((17,), dtype=np.float32)

    # --- Feature 1: FFT high-frequency energy ---
    # FFT captures the regular periodic screen-grid/moiré patterns that manifest as high-frequency energy peaks.
    t0 = time.perf_counter()
    fft = np.fft.fft2(resized)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.abs(fft_shift)
    cy, cx = 250, 250
    # Diagonal of 500x500 is ~707.1; 10% radius is ~70.7 pixels.
    y, x = np.ogrid[:500, :500]
    dist_from_center = np.sqrt((y - cy)**2 + (x - cx)**2)
    high_freq_mask = dist_from_center >= 70.7
    high_freq_sum = np.sum(magnitude[high_freq_mask])
    total_energy = np.sum(magnitude)
    features[0] = high_freq_sum / (total_energy + 1e-9)
    t_fft = (time.perf_counter() - t0) * 1000.0

    # --- Features 2-11: Uniform Local Binary Pattern (LBP) Histogram ---
    # LBP texture descriptors capture microscopic display pixel structures and glass surface details that differ from natural textures.
    t0 = time.perf_counter()
    lbp = local_binary_pattern(resized, P=8, R=1, method='uniform')
    # Compute the 10-bin histogram. The method='uniform' outputs values 0-9.
    lbp_hist, _ = np.histogram(lbp, bins=10, range=(0, 10))
    lbp_hist = lbp_hist.astype(np.float32) / (np.sum(lbp_hist) + 1e-9)
    # Assign the full 10-bin histogram directly.
    features[1:11] = lbp_hist
    t_lbp = (time.perf_counter() - t0) * 1000.0

    # --- Feature 12: Laplacian variance ---
    # Captures focus/blur; screen recaptures are often double-blurred (camera lens focus + screen panel rendering), yielding lower variance.
    t0 = time.perf_counter()
    features[11] = cv2.Laplacian(resized, cv2.CV_64F).var()
    t_laplacian = (time.perf_counter() - t0) * 1000.0

    # --- Feature 13: Image entropy ---
    # Measures complexity/randomness; screens display artificial scenes with reduced dynamic range, often changing the entropy from natural photos.
    t0 = time.perf_counter()
    hist_256, _ = np.histogram(resized, bins=256, range=(0, 256))
    p = hist_256.astype(np.float32) / (np.sum(hist_256) + 1e-9)
    features[12] = scipy.stats.entropy(p, base=2)
    t_entropy = (time.perf_counter() - t0) * 1000.0

    # --- Feature 14: Edge density ---
    # Detects sharp artificial screen borders or soft pixelated moiré boundaries; Canny thresholds 100 and 200 are chosen to find clear edges.
    t0 = time.perf_counter()
    edges = cv2.Canny(resized, 100, 200)
    features[13] = np.mean(edges > 0)
    t_canny = (time.perf_counter() - t0) * 1000.0

    # --- Feature 15: Brightness mean ---
    # Identifies lighting bias; active screen panels emit backlight, making recaptured images generally brighter or differently balanced.
    t0 = time.perf_counter()
    features[14] = np.mean(resized) / 255.0
    t_mean = (time.perf_counter() - t0) * 1000.0

    # --- Feature 16: Brightness std dev ---
    # Assesses intensity spread; screen hardware limitations restrict the standard deviation of pixel values compared to natural daylight dynamics.
    t0 = time.perf_counter()
    features[15] = np.std(resized) / 255.0
    t_std = (time.perf_counter() - t0) * 1000.0

    # --- Feature 17: Contrast ---
    # Michelson contrast highlights screen panel limitations in showing pure blacks or extreme highlights due to glare/backlight.
    t0 = time.perf_counter()
    min_val = float(np.min(resized))
    max_val = float(np.max(resized))
    features[16] = (max_val - min_val) / (max_val + min_val + 1e-9)
    t_contrast = (time.perf_counter() - t0) * 1000.0

    # Print timing breakdown to stderr if DEBUG_TIMING is enabled
    if DEBUG_TIMING:
        total_t = t_load_resize + t_fft + t_lbp + t_laplacian + t_entropy + t_canny + t_mean + t_std + t_contrast
        print("   --- Feature Timing Breakdown ---", file=sys.stderr)
        print(f"   Load/Resize:     {t_load_resize:.2f} ms", file=sys.stderr)
        print(f"   FFT Energy:      {t_fft:.2f} ms", file=sys.stderr)
        print(f"   LBP Histogram:   {t_lbp:.2f} ms", file=sys.stderr)
        print(f"   Laplacian Var:   {t_laplacian:.2f} ms", file=sys.stderr)
        print(f"   Entropy:         {t_entropy:.2f} ms", file=sys.stderr)
        print(f"   Canny Edges:     {t_canny:.2f} ms", file=sys.stderr)
        print(f"   Brightness Mean: {t_mean:.2f} ms", file=sys.stderr)
        print(f"   Brightness Std:  {t_std:.2f} ms", file=sys.stderr)
        print(f"   Contrast:        {t_contrast:.2f} ms", file=sys.stderr)
        print(f"   Total:           {total_t:.2f} ms", file=sys.stderr)
        print("   ---------------------------------", file=sys.stderr)

    return features
