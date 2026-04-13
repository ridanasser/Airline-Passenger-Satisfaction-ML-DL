# Airline Passenger Satisfaction Prediction

## Abstract/Overview
This project focuses on predicting airline passenger satisfaction using Machine Learning (ML) and Deep Learning (DL) techniques. The goal is to analyze various factors influencing passenger satisfaction and provide insights to improve service quality.

## Repository Structure
- `app_ML.ipynb`
- `app_DL.ipynb`
- `airline.csv`
- `random_forest_airline_model.pkl`
- `dl_airline_satisfaction_model.h5`
- `plots/`

## Dataset Description
The dataset contains about 26,000 rows and 25 columns. The target variable is passenger satisfaction.

## ML Pipeline Steps
1. **Cleaning:**
   - Drop `Unnamed: 0` and `id`
   - Fill `Arrival Delay in Minutes` with the median value
   - Encode categorical features using `LabelEncoder`
   - Set the target variable as binary
   - Train/test split (80/20)
2. **Training:**
   - Train a `RandomForestClassifier`
3. **Evaluation:**
   - Evaluate the model with accuracy, classification report, confusion matrix, and ROC curve
   - Save the model using `joblib`

## ML Baselines
- SVM with RBF kernel
- Logistic Regression (max_iter=1000)

### Comparative AUC/Accuracy
Refer to the report for comparative AUC and accuracy metrics.

## DL Pipeline Steps
1. **Preprocessing:**
   - Standardizing features using `StandardScaler`
2. **Model Structure:**
   - Basic model: Sequential Dense (64-32-1)
   - Enhanced model: (128-64-32) with `Dropout(0.3)`
3. **Compilation:**
   - Optimizer: Adam (lr=0.001)
   - Loss function: Binary Crossentropy
4. **Training:**
   - Train for 20 epochs with batch size of 32 and validation split of 0.2
5. **Evaluation:**
   - Perform evaluation, confusion matrix and ROC curve analysis
   - Save the model as `.h5`

## Key Findings
- Factors such as online boarding, inflight wifi, class, and type of travel are significant in determining passenger satisfaction.
- Both Random Forest and Deep Learning models achieved an AUC of approximately 0.99.

## Sample Commands to Run Notebooks Locally
```bash
# Install required packages
pip install jupyter pandas scikit-learn seaborn matplotlib tensorflow keras joblib

# Run the Jupyter Notebook
jupyter notebook app_ML.ipynb
```

## Environment Requirements
- Python
- Jupyter
- Pandas
- Scikit-learn
- Seaborn
- Matplotlib
- TensorFlow/Keras
- Joblib

## Loading and Using Saved Models for Inference
### Load Random Forest Model
```python
import joblib
model_rf = joblib.load('random_forest_airline_model.pkl')
```

### Load Deep Learning Model
```python
from tensorflow.keras.models import load_model
model_dl = load_model('dl_airline_satisfaction_model.h5')
```

### Preprocessing Must Match Training
Ensure that the preprocessing steps applied during model training are also applied to new data for inference.

## Plot Examples
![Feature Importance - Random Forest](plots/FI_RF.png)
![Confusion Matrix - Random Forest](plots/CM_RF.png)
![ROC Curve - Random Forest & Logistic Regression](plots/ROC_RF-LR.png)
![Confusion Matrix - Deep Learning](plots/CM_DL.png)
![ROC Curve - Basic Model](plots/ROC_basic.png)
![ROC Curve - Enhanced Model](plots/ROC_enhanced.png)
![Learning Curve - Basic Model](plots/LC_basic.png)
![Learning Curve - Enhanced Model](plots/LC_enhanced.png)
![Comparison ROC](plots/comparison_ROC.png)
![Comparison Learning Curve](plots/comparison_LC.png)

## Acknowledgements and References
This project is a course project. Report authors: Lynn Didi & Rida Nasser. Special thanks to ChatGPT for assistance.