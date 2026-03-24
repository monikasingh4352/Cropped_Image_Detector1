import cv2
import numpy as np
import os
import csv

def clamp01(x):
    return float(max(0.0, min(1.0, x)))


    target_width = 800
    h, w = img.shape[:2]
    if w != target_width:
        ratio = target_width / float(w)
       
        img = cv2.resize(img, (target_width, int(h * ratio)), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    total_area = h * w
    
   
    v = np.median(gray)
    sigma = 0.33
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, lower, upper)

    score = 0.0
    b = max(8, int(min(h, w) * 0.08)) 
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    border_lap = np.concatenate([lap[:b,:].ravel(), lap[-b:,:].ravel(), lap[:,:b].ravel(), lap[:,-b:].ravel()])
    center_lap = lap[b:-b,b:-b].ravel()
    center_var = np.var(center_lap) + 1e-6
    texture_diff = clamp01(abs(np.var(border_lap) - center_var) / center_var)
    if texture_diff < 0.20: 
        score += 0.25 
    border_e = np.sum(edges[:b,:]) + np.sum(edges[-b:,:]) + np.sum(edges[:,:b]) + np.sum(edges[:,-b:])
    center_e = np.sum(edges[b:-b, b:-b]) + 1
    edge_border_ratio = clamp01(border_e / center_e)
    if edge_border_ratio > 0.35: 
        score += 0.35 
    non_zero_pts = cv2.findNonZero(edges)
    if non_zero_pts is not None:
        x, y, box_w, box_h = cv2.boundingRect(non_zero_pts)
        fill_ratio = (box_w * box_h) / total_area
        
        if fill_ratio > 0.92: 
            score += 0.30  
        elif fill_ratio < 0.50: 
            score -= 0.50 

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        c_area = cv2.contourArea(largest_contour)
        
       
        if total_area * 0.4 < c_area < total_area * 0.98:
            peri = cv2.arcLength(largest_contour, True)
            approx = cv2.approxPolyDP(largest_contour, 0.02 * peri, True)
            
            if len(approx) == 4:
            
                score -= 0.60 
 
    if score >= 0.40:
        return 1, score
    else:
        return 0, score

def evaluate_dataset(dataset_path, labels_csv):
    
    ground_truth = {}
    
    try:
        with open(labels_csv, mode='r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader, None) 
            for row in reader:
                if len(row) >= 2:
                    filename = os.path.basename(row[0].strip())
                    label = str(row[1]).strip().lower()
                    if label in ['0', '1']:
                        ground_truth[filename] = int(label)
    except Exception as e:
        print(f"CRITICAL ERROR: {e}")
        return

    total = 0
    correct = 0
    TP = TN = FP = FN = 0

    if not os.path.exists(dataset_path):
        print(f"Folder not found: {dataset_path}")
        return

    for root, _, files in os.walk(dataset_path):
        for filename in files:
            if not filename.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp')):
                continue
            if filename not in ground_truth:
                continue

            img_path = os.path.join(root, filename)
            img = cv2.imread(img_path)
            
            if img is None:
                continue

            predicted, score = detect_cropped(img)
            true_label = ground_truth[filename]

            total += 1
            if predicted == true_label:
                correct += 1

            if true_label == 1 and predicted == 1: TP += 1
            elif true_label == 0 and predicted == 0: TN += 1
            elif true_label == 0 and predicted == 1: FP += 1
            elif true_label == 1 and predicted == 0: FN += 1

    accuracy = correct / total if total > 0 else 0

    print("\n" + "="*40)
    print(f"Total Valid Images: {total}")
    print(f"Final Accuracy:     {accuracy*100:.2f}%")
    print("-" * 40)
    print(f"TP: {TP} | TN: {TN}")
    print(f"FP: {FP} | FN: {FN}")
    print("="*40 + "\n")

if __name__ == "__main__":
   
    DATASET_PATH = r"C:\Users\monika\Desktop\projectv\final_dataset"
    LABELS_CSV = r"C:\Users\monika\Desktop\projectv\labels2.csv"

    evaluate_dataset(DATASET_PATH, LABELS_CSV)