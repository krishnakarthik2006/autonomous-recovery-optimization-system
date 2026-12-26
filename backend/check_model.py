import warnings
warnings.filterwarnings("ignore")

from app.prediction import get_model_evaluation

ev = get_model_evaluation()
print("=== Prediction Model Evaluation ===")
print("Data source     :", ev["data_source"])
print("Split method    :", ev["split_method"])
print("SMOTE applied   :", ev["smote_applied"])
print("Train samples   :", ev["training_samples"])
print("Test samples    :", ev["test_samples"])
print("Pos rate train  :", ev["positive_class_rate_train"])
print("Pos rate test   :", ev["positive_class_rate_test"])
print("Threshold       :", ev["classification_threshold"])
print("Accuracy        :", ev["accuracy"], "| CI:", ev["accuracy_ci_95"])
print("Precision       :", ev["precision"])
print("Recall          :", ev["recall"])
print("F1              :", ev["f1"])
print("ROC-AUC         :", ev["roc_auc"])
print("Feature importances:")
for k, v in ev["feature_importances"].items():
    print(f"  {k:<35} {v}")
