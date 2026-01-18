from  modules import *

# ============================
# 📊 Visualization Utilities
# ============================
def plot_regression(y_true, y_pred, title="Regression Plot"):
    """Plots predicted vs. actual values."""
    plt.figure(figsize=(8, 6))
    sns.regplot(x=y_true, y=y_pred, ci=None, line_kws={"color": "red"}, scatter_kws={'alpha': 0.5})
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', label="Perfect Prediction")
    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def compute_mae_mse(y_true, y_pred):
    """
    Computes normalized MAE and MSE using min-max scaling.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_min, y_max = np.min(y_true), np.max(y_true)

    if y_max == y_min:
        raise ValueError("Cannot normalize constant values.")

    # Normalize to [0, 1]
    y_true_norm = (y_true - y_min) / (y_max - y_min)
    y_pred_norm = (y_pred - y_min) / (y_max - y_min)

    mae = mean_absolute_error(y_true_norm, y_pred_norm)
    mse = mean_squared_error(y_true_norm, y_pred_norm)
    return mae, mse


# ============================
# 🧠 Feature Extraction
# ============================
DATA_DIR = "cleansed_dataset"
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png")
IMG_SIZE = (224, 224)
MAX_WORKERS = 4
FEATURE_NAMES = [
    "mean_intensity", "std_intensity", "entropy", "laplacian_var",
    "high_freq_energy", "snr_est", "R_mean", "G_mean", "B_mean",
    "R_std", "G_std", "B_std", "fft_high_freq_ratio"
]


def extract_features_from_image(image, size=IMG_SIZE):
    try:
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        features = {
            "mean_intensity": np.mean(gray),
            "std_intensity": np.std(gray)
        }

        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        hist /= (np.sum(hist) + 1e-8)
        features["entropy"] = entropy(hist + 1e-8)

        features["laplacian_var"] = cv2.Laplacian(gray, cv2.CV_64F).var()

        kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
        high_pass = cv2.filter2D(gray, -1, kernel)
        features["high_freq_energy"] = np.mean(np.square(high_pass))

        signal_power = np.mean(np.square(gray))
        noise_power = features["high_freq_energy"]
        features["snr_est"] = 10 * np.log10(signal_power / (noise_power + 1e-8))

        b, g, r = cv2.split(image)
        for ch, name in zip([r, g, b], ["R", "G", "B"]):
            features[f"{name}_mean"] = np.mean(ch)
            features[f"{name}_std"] = np.std(ch)

        fft = np.fft.fft2(gray)
        fft_shift = np.fft.fftshift(fft)
        magnitude = np.abs(fft_shift)
        total_energy = np.sum(magnitude) + 1e-8
        center = magnitude[
            gray.shape[0] // 4: -gray.shape[0] // 4,
            gray.shape[1] // 4: -gray.shape[1] // 4
        ]
        features["fft_high_freq_ratio"] = np.sum(center) / total_energy

        return list(features.values())
    except Exception as e:
        print(f"⚠️ Feature extraction failed: {e}")
        return None


def process_single_image(image_path, iso_value, size=IMG_SIZE):
    try:
        image = cv2.imread(image_path)
        if image is None:
            return None, None
        features = extract_features_from_image(image, size)
        return (features, iso_value) if features is not None else (None, None)
    except Exception as e:
        print(f"⚠️ Error processing {image_path}: {e}")
        return None, None


# ============================
# 🚀 Main Pipeline
# ============================
def main():
    FEATURES_FILE = "features/features_data.pkl"
    os.makedirs("features", exist_ok=True)
    os.makedirs("model", exist_ok=True)

    if os.path.exists(FEATURES_FILE):
        print("📂 Loading saved features...")
        data = joblib.load(FEATURES_FILE)
        features_array = data["features"]
        labels_array = data["labels"]
    else:
        print("🔹 Extracting features...")
        features_list, labels_list = [], []

        for root, _, files in os.walk(DATA_DIR):
            folder = os.path.basename(root)
            image_files = [f for f in files if f.lower().endswith(VALID_EXTENSIONS)]
            if not image_files:
                continue

            match = re.search(r'iso_(\d+)', folder, re.IGNORECASE)
            if not match:
                continue

            iso_value = float(match.group(1))
            image_paths = [os.path.join(root, f) for f in image_files]
            process_func = partial(process_single_image, iso_value=iso_value, size=IMG_SIZE)

            with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
                results = list(tqdm(executor.map(process_func, image_paths),
                                    total=len(image_paths),
                                    desc=f"Extracting {folder}", unit="image"))

            for feat, lbl in results:
                if feat is not None:
                    features_list.append(feat)
                    labels_list.append(lbl)

        if not features_list:
            raise ValueError("❌ No valid images found in dataset.")

        features_array = np.array(features_list)
        labels_array = np.array(labels_list)
        joblib.dump({"features": features_array, "labels": labels_array}, FEATURES_FILE)
        print(f"✅ Saved extracted features to {FEATURES_FILE}")

    print("\n🔹 Preprocessing data...")

    # Split first to avoid leakage
    X_train, X_test, y_train, y_test = train_test_split(
        features_array, labels_array, test_size=0.2, random_state=42, shuffle=True
    )

    # Normalize
    feature_scaler = MinMaxScaler()
    print(feature_scaler)
    label_scaler = MinMaxScaler()
    print(label_scaler)

    X_train_scaled = feature_scaler.fit_transform(X_train)
    print(X_train_scaled)
    X_test_scaled = feature_scaler.transform(X_test)
    print(X_test_scaled)
    # exit(0)

    y_train_scaled = label_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
    y_test_scaled = label_scaler.transform(y_test.reshape(-1, 1)).ravel()
    print(f"🔍 Base feature count (before polynomial): {X_train_scaled.shape[1]}")


        # 🔧 Configuration
    USE_POLYNOMIAL = True   # ✅ Toggle polynomial feature enhancement
    POLY_DEGREE = 3         # You can tune this (2 or 3 is typical)
    # ✅ Optional Polynomial Feature Expansion
    if USE_POLYNOMIAL:
        from sklearn.preprocessing import PolynomialFeatures
        print(f"🔹 Applying Polynomial Feature Expansion (degree={POLY_DEGREE})...")
        poly = PolynomialFeatures(degree=POLY_DEGREE, include_bias=False)
        X_train_scaled = poly.fit_transform(X_train_scaled)
        X_test_scaled = poly.transform(X_test_scaled)
        print(f"✅ Feature space expanded: {X_train_scaled.shape[1]} features")
    # Model setup
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )

    # 10-fold CV
    kfold = KFold(n_splits=10, shuffle=True, random_state=42)
    mae_list, mse_list, r2_list = [], [], []
    best_r2 = -np.inf

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X_train_scaled), 1):
        print(f"\n🔄 Fold {fold}")
        X_tr, X_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
        y_tr, y_val = y_train_scaled[train_idx], y_train_scaled[val_idx]

        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)

        mae, mse = compute_mae_mse(y_val, preds)
        r2 = r2_score(y_val, preds)

        mae_list.append(mae)
        mse_list.append(mse)
        r2_list.append(r2)

        print(f" 📊 MAE={mae:.5f}, MSE={mse:.5f}, R²={r2:.5f}")

        if r2 > best_r2:
            best_r2 = r2
            joblib.dump(model, "model/trained_model.pkl")
            joblib.dump(feature_scaler, "model/feature_scaler.pkl")
            joblib.dump(label_scaler, "model/label_scaler.pkl")

    print("\n✅ Average Cross-Validation Results:")
    print(f" MAE: {np.mean(mae_list):.6f}")
    print(f" MSE: {np.mean(mse_list):.6f}")
    print(f" R² : {np.mean(r2_list):.6f}")

    # Load best model
    best_model = joblib.load("model/trained_model.pkl")
    print("\n📦 Best model loaded successfully.")

    # Test evaluation
    test_preds = best_model.predict(X_test_scaled)
    mae, mse = compute_mae_mse(y_test_scaled, test_preds)
    r2 = r2_score(y_test_scaled, test_preds)

    print("\n📈 Test Set Performance:")
    print(f" MAE = {mae:.6f}")
    print(f" MSE = {mse:.6f}")
    print(f" R²  = {r2:.6f}")

    plot_regression(y_test_scaled, test_preds, "Test Set Predictions")

    return {
        "model": best_model,
        "feature_scaler": feature_scaler,
        "label_scaler": label_scaler,
        "metrics": {"mae": mae, "mse": mse, "r2": r2}
    }


if __name__ == "__main__":
    results = main()
