"""Load the trained model and predict on a few samples from the dataset."""
from pathlib import Path

import joblib
from sklearn.datasets import load_breast_cancer

model_path = Path(__file__).parent / "outputs" / "breast_cancer_svm.joblib"
if not model_path.exists():
    raise SystemExit("Run `python train.py` first to create the model.")

model = joblib.load(model_path)
data = load_breast_cancer(as_frame=True)
samples = data.data.iloc[:5]
labels = data.target.iloc[:5]

for i, (pred, p, true) in enumerate(
    zip(model.predict(samples), model.predict_proba(samples), labels)
):
    print(
        f"Sample {i}: predicted={data.target_names[pred]:9s} "
        f"(P(benign)={p[1]:.3f})  actual={data.target_names[true]}"
    )
