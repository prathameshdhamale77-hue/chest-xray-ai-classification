
import argparse
import json
import tensorflow as tf
from tensorflow import keras

from src.config import (
    DATA_DIR,
    ARTIFACT_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    SEED
)

from src.model import build_model


def load_split(name, batch_size, image_size):
    """Load images from the requested dataset folder."""

    dataset = keras.utils.image_dataset_from_directory(
        DATA_DIR / name,
        class_names=["NORMAL", "PNEUMONIA"],
        label_mode="binary",
        image_size=image_size,
        batch_size=batch_size,
        shuffle=(name == "train"),
        seed=SEED
    )

    return dataset.prefetch(tf.data.AUTOTUNE)


def main():

    parser = argparse.ArgumentParser(
        description="Train a CNN for chest X-ray classification"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=IMAGE_SIZE[0]
    )

    args = parser.parse_args()

    # Image dimensions
    image_size = (args.image_size, args.image_size)

    # Load training and validation datasets
    print("\nLoading training dataset...")

    train_ds = load_split(
        "train",
        args.batch_size,
        image_size
    )

    print("\nLoading validation dataset...")

    val_ds = load_split(
        "val",
        args.batch_size,
        image_size
    )

    # Build CNN model
    print("\nBuilding CNN model...")

    model = build_model(image_size)

    model.summary()

    # Training callbacks
    callbacks = [

        keras.callbacks.ModelCheckpoint(
            filepath=ARTIFACT_DIR / "best_model.keras",
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1
        ),

        keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),

        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=1e-7,
            verbose=1
        )
    ]

    # Train model
    print("\nStarting CNN training...\n")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks
    )

    # Save training history
    history_data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    history_path = ARTIFACT_DIR / "history.json"

    with open(history_path, "w") as file:
        json.dump(history_data, file, indent=4)

    # Save final model
    model.save(ARTIFACT_DIR / "last_model.keras")

    print("\nTraining completed successfully!")

    print(f"Best model saved at: {ARTIFACT_DIR / 'best_model.keras'}")

    print(f"Final model saved at: {ARTIFACT_DIR / 'last_model.keras'}")

    print(f"Training history saved at: {history_path}")


if __name__ == "__main__":
    main()
