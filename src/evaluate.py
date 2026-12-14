import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, ConfusionMatrixDisplay
)
from src.config import DATA_DIR, ARTIFACT_DIR, IMAGE_SIZE, BATCH_SIZE, CLASS_NAMES

def main():
    model_path = ARTIFACT_DIR / "best_model.keras"
    if not model_path.exists():
        raise FileNotFoundError("Train the model first: artifacts/best_model.keras not found.")

    test_ds = keras.utils.image_dataset_from_directory(
        DATA_DIR / "test", class_names=CLASS_NAMES, label_mode="binary",
        image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, shuffle=False
    )
    y_true = np.concatenate([y.numpy().ravel() for _, y in test_ds]).astype(int)
    model = keras.models.load_model(model_path)
    probabilities = model.predict(test_ds).ravel()
    y_pred = (probabilities >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_pneumonia": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_pneumonia": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_pneumonia": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": 0.5,
        "class_order": CLASS_NAMES,
        "warning": "Educational dataset metrics only; not clinical performance."
    }
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES)
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Test-set confusion matrix")
    plt.tight_layout()
    plt.savefig(ARTIFACT_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    # Show a sample of errors, using the same unshuffled dataset order.
    image_paths = test_ds.file_paths
    errors = np.flatnonzero(y_true != y_pred)[:12]
    if len(errors):
        cols = 3
        rows = int(np.ceil(len(errors) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
        axes = np.array(axes).reshape(-1)
        for ax in axes:
            ax.axis("off")
        for ax, idx in zip(axes, errors):
            img = keras.utils.load_img(image_paths[idx], target_size=IMAGE_SIZE)
            ax.imshow(img)
            ax.set_title(f"True: {CLASS_NAMES[y_true[idx]]}\nPred: {CLASS_NAMES[y_pred[idx]]}")
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(ARTIFACT_DIR / "misclassified.png", dpi=160)
        plt.close()
    else:
        print("No misclassified examples in this test run.")

if __name__ == "__main__":
    main()
