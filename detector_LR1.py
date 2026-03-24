import cv2
import numpy as np
import os
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix

def clamp01(x):
    return float(max(0.0, min(1.0, x)))

def get_jpeg_feature(path):
    try:
        return 1.0 if Image.open(path).format == "JPEG" else 0.0
    except:
        return 0.0


def extract_all_features(image_path):
   
    jpeg_feat = get_jpeg_feature(image_path)
    
    img = cv2.imread(image_path)
    if img is None:
        return None

    orig_h, orig_w = img.shape[:2]
    aspect_feat = clamp01(abs((orig_w / orig_h) - 1.0))

    target_width = 800
    if orig_w != target_width:
        ratio = target_width / float(orig_w)
        img = cv2.resize(img, (target_width, int(orig_h * ratio)), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    total_area = h * w

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)


   
    fill_ratio = 0.0
    non_zero_pts = cv2.findNonZero(edges)
    if non_zero_pts is not None:
        x, y, box_w, box_h = cv2.boundingRect(non_zero_pts)
        fill_ratio = (box_w * box_h) / total_area

   
    bx2, by2 = max(2, int(w * 0.02)), max(2, int(h * 0.02))
    border_pixels_2 = np.concatenate([
        gray[:by2, :].ravel(), gray[h-by2:, :].ravel(),
        gray[by2:h-by2, :bx2].ravel(), gray[by2:h-by2, w-bx2:].ravel()
    ])
    border_variance = float(np.var(border_pixels_2))

   
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dilated = cv2.dilate(edges, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    touching_area, total_c_area = 0, 0
    for cnt in contours:
        cx, cy, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        total_c_area += area
        if cx <= 15 or cy <= 15 or (cx + cw) >= (w - 15) or (cy + ch) >= (h - 15):
            touching_area += area
    touch_ratio = (touching_area / total_c_area) if total_c_area > 0 else 0.0

  
    has_quadrilateral = 0.0
    contours_edge, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours_edge:
        largest_contour = max(contours_edge, key=cv2.contourArea)
        c_area = cv2.contourArea(largest_contour)
        if total_area * 0.2 < c_area < total_area * 0.95:
            peri = cv2.arcLength(largest_contour, True)
            approx = cv2.approxPolyDP(largest_contour, 0.04 * peri, True)
            if len(approx) == 4:
                has_quadrilateral = 1.0

   
    b8 = max(8, int(min(h, w) * 0.08))

    border_e = np.sum(edges[:b8,:]) + np.sum(edges[-b8:,:]) + np.sum(edges[:,:b8]) + np.sum(edges[:,-b8:])
    center_e = np.sum(edges[b8:-b8, b8:-b8]) + 1
    edge_border_ratio = clamp01(border_e / center_e)
    border_gray = np.concatenate([gray[:b8,:].ravel(), gray[-b8:,:].ravel(), gray[:,:b8].ravel(), gray[:,-b8:].ravel()])
    center_gray = gray[b8:-b8, b8:-b8].ravel()
    noise_diff = clamp01(abs(np.std(border_gray) - np.std(center_gray)) / 255.0)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    border_lap = np.concatenate([lap[:b8,:].ravel(), lap[-b8:,:].ravel(), lap[:,:b8].ravel(), lap[:,-b8:].ravel()])
    center_lap = lap[b8:-b8, b8:-b8].ravel()
    texture_diff = clamp01(abs(np.var(border_lap) - np.var(center_lap)) / (np.var(center_lap) + 1e-6))
    mag = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    border_mag = np.concatenate([mag[:b8,:].ravel(), mag[-b8:,:].ravel(), mag[:,:b8].ravel(), mag[:,-b8:].ravel()])
    center_mag = mag[b8:-b8, b8:-b8].ravel()
    freq_diff = clamp01(np.mean(border_mag) / (np.mean(center_mag) + 1e-6))
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    interp_strength = clamp01(np.mean(np.sqrt(gx**2 + gy**2)) / 255.0)

   
    return {
        "fill_ratio": fill_ratio,
        "border_variance": border_variance,
        "touch_ratio": touch_ratio,
        "has_quadrilateral": has_quadrilateral,
        "edge_border_ratio": edge_border_ratio,
        "noise_diff": noise_diff,
        "texture_diff": texture_diff,
        "freq_diff": freq_diff,
        "interp_strength": interp_strength,
        "aspect_ratio": aspect_feat,
        "is_jpeg": jpeg_feat
    }


def process_folder(folder_path, csv_path):
    print(f"Processing folder: {folder_path}")
    label_df = pd.read_csv(csv_path)
    
   
    label_df['label'] = label_df['label'].astype(str).str.strip().map({'1': 1, '0': 0, 'cropped': 1, 'not_cropped': 0})
    label_map = dict(zip(label_df.iloc[:, 0].str.strip(), label_df['label']))

    rows, labels = [], []
    count = 0

    for file in os.listdir(folder_path):
        if not file.lower().endswith((".jpg", ".png", ".jpeg", ".bmp")):
            continue
        if file not in label_map or pd.isna(label_map[file]):
            continue

        path = os.path.join(folder_path, file)
        features = extract_all_features(path)
        
        if features is not None:
            features["image"] = file
            rows.append(features)
            labels.append(label_map[file])
    
    
    
            count += 1
            if count % 200 == 0:
                print(f"  Extracted {count} images...")

    return pd.DataFrame(rows), np.array(labels)

if __name__ == "__main__":
   
    TRAIN_IMG_DIR = r"C:\Users\monika\Desktop\project1_CD\dataset_split\train"
    TRAIN_LABELS  = r"C:\Users\monika\Desktop\project1_CD\dataset_split\train_labels.csv"

    TEST_IMG_DIR  = r"C:\Users\monika\Desktop\project1_CD\dataset_split\test"
    TEST_LABELS   = r"C:\Users\monika\Desktop\project1_CD\dataset_split\test_labels.csv"

    OUTPUT_CSV    = r"C:\Users\monika\Desktop\project1_CD\crop_detector\test_predictions_logistic.csv"

   
    print("--- PHASE 1: EXTRACTING TRAINING DATA ---")
    train_df, y_train = process_folder(TRAIN_IMG_DIR, TRAIN_LABELS)
    X_train = train_df.drop(columns=["image"]).values

    print("\n--- PHASE 2: TRAINING LOGISTIC REGRESSION MODEL ---")
    
   
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000, 
            class_weight="balanced", 
            random_state=42
        )
    )
    
    model.fit(X_train, y_train)
    print("Model training completed successfully!")

    
    print("\n--- PHASE 3: EXTRACTING TEST DATA ---")
    test_df, y_test = process_folder(TEST_IMG_DIR, TEST_LABELS)
    X_test = test_df.drop(columns=["image"]).values

    
    print("\n--- PHASE 4: EVALUATION ---")
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.50).astype(int)

    acc = accuracy_score(y_test, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print("\n" + "="*45)
    print(" LOGISTIC REGRESSION DETECTOR REPORT")
    print("="*45)
    print(f"Total Test Images: {len(y_test)}")
    print(f"Overall Accuracy:  {acc*100:.2f}%\n")
    
    print("--- CONFUSION MATRIX ---")
    print(f"TP (Cropped -> Cropped):      {tp}")
    print(f"TN (Not Cropped -> Not Crop): {tn}")
    print(f"FP (Not Crop -> Cropped):     {fp}")
    print(f"FN (Cropped -> Not Crop):     {fn}")
    
    print("\n--- WHAT THE AI LEARNED (Feature Coefficients) ---")
    print("Positive (+) numbers push toward Cropped")
    print("Negative (-) numbers push toward Not Cropped")
    
    feature_names = train_df.drop(columns=["image"]).columns
   
    weights = model.named_steps['logisticregression'].coef_[0]
    
    feature_impacts = list(zip(feature_names, weights))
    feature_impacts.sort(key=lambda x: abs(x[1]), reverse=True)
    
    for name, weight in feature_impacts:
        print(f"{name:<20}: {weight:+.4f}")
    print("="*45)

    test_df["ml_probability"] = y_prob
    test_df["prediction"] = y_pred
    test_df["ground_truth"] = y_test
    test_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nDetailed predictions saved to: {OUTPUT_CSV}")