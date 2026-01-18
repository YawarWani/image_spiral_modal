from modules import *
from train import extract_features_from_image, IMG_SIZE


USE_POLYNOMIAL = True
POLY_DEGREE = 3
poly = PolynomialFeatures(degree=POLY_DEGREE, include_bias=False) if USE_POLYNOMIAL else None

# Load artifacts
model = joblib.load("spiral_train_model/trained_model.pkl")
feature_scaler = joblib.load("spiral_train_model/feature_scaler.pkl")
label_scaler = joblib.load("spiral_train_model/label_scaler.pkl")

def predict_iso(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    features = extract_features_from_image(image, size=IMG_SIZE)
    if features is None:
        raise ValueError("Feature extraction failed.")

    X = np.array(features).reshape(1, -1)
    X = feature_scaler.transform(X)

    if USE_POLYNOMIAL and poly is not None:
        # Fit only if not fitted yet (for first time)
        if not hasattr(poly, "n_input_features_"):
            poly.fit(X)  
        X = poly.transform(X)

    pred_scaled = model.predict(X)
    iso_pred = label_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()[0]

    return iso_pred

# Example usage
if __name__ == "__main__":
    unknown_image_path = "640_2.jpg"
    predicted_iso = predict_iso(unknown_image_path)
    print(f"Predicted ISO: {predicted_iso:.2f}")
