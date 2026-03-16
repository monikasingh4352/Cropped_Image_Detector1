# Cropped Image Detector

## Project Overview
This project is an intelligent computer vision tool designed to analyze and detect whether an image has been cropped. It evaluates images by extracting structural and visual heuristics and then passes those features through trained machine learning classifiers to determine the image's original state.

This multi-tiered approach allows for both fast, rule-based filtering and deeper, data-driven analysis, making it highly suitable for automated image processing pipelines.

## Methodology
The detection pipeline is broken down into two main phases:

1. **Heuristic Analysis:**
   * Extracts rule-based visual features from the image (e.g., edge artifacts, aspect ratio anomalies, composition imbalances, and border analysis).
   * Acts as a baseline filter to flag obvious cropping.

2. **Machine Learning Classification:**
   * **Random Forest:** Utilizes an ensemble of decision trees to evaluate the extracted heuristic features, handling complex, non-linear relationships to classify the image state.
   * **Logistic Regression:** Provides a probabilistic baseline model to evaluate feature importance and offer a fast, interpretable classification score.

## Technologies Used
* **Python 3.x**
* **OpenCV (`cv2`) & NumPy:** For image processing and heuristic feature extraction.
* **Scikit-Learn (`sklearn`):** For training and evaluating the Random Forest and Logistic Regression models.

## Dataset Setup
If you are running this model on the original training or testing dataset, please note that the images are hosted externally due to file size constraints.

1. Download the `dataset.zip` file here: https://drive.google.com/drive/folders/1OqheOMRDbU8uAtAr0f8NYgzErMJy_fGw?usp=drive_link
                                        https://drive.google.com/drive/folders/1vsU-u6-WKXr1CBi2jxOFQvGiGWIrQ-U2?usp=drive_link
3. Extract the downloaded folder and place it in the root directory of this project before running the scripts.

