# Breast Cancer Prediction (Binary Classification)

Predicts whether a breast tumour is **malignant** or **benign** from 30 numeric
features computed from cell-nucleus images (Wisconsin Diagnostic dataset, 569 samples,
bundled with scikit-learn, so no download needed).

## What it does
1. Loads data and makes a stratified 80/20 train/test split.
2. Compares Logistic Regression, SVM (RBF) and Random Forest using 5-fold CV ROC-AUC.
3. Tunes the SVM with `GridSearchCV` (C, gamma).
4. Evaluates once on the untouched test set: classification report, ROC-AUC, confusion matrix, ROC curve.
5. Shows top features with a Random Forest, and saves the trained model.

## Results (seed 42)
- CV ROC-AUC: Logistic Regression 0.996, SVM 0.996, Random Forest 0.990
- Tuned SVM on test set: accuracy ~0.98, ROC-AUC ~0.998

## Run
```bash
pip install -r requirements.txt
python train.py     # trains, prints metrics, saves plots + model to outputs/
python predict.py   # loads the saved model and predicts a few samples
```

## Files
- `train.py`: full pipeline
- `predict.py`: inference demo
- `outputs/`: plots (`confusion_matrix.png`, `roc_curve.png`, `model_comparison.png`, `feature_importance.png`) and `breast_cancer_svm.joblib`

## Ideas to extend
- Try XGBoost / LightGBM, or tune the decision threshold to favour recall on malignant cases.
- Add SHAP for per-prediction explanations.
- Wrap `predict.py` in a small Flask/Streamlit app.

> Educational project only. Not a medical diagnostic tool.
