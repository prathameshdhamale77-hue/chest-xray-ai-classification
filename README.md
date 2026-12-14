# Chest X-Ray AI Classification

An educational deep learning project that uses a Convolutional Neural Network (CNN) to classify chest X-ray images into two categories: NORMAL and PNEUMONIA.

## Project Overview

This project explores medical image classification using TensorFlow and Keras. It includes image preprocessing, CNN training, model evaluation, and an interactive Streamlit dashboard.

**Important:** This is an educational prototype, not a clinically validated medical device. Its predictions must not be used for diagnosis or treatment decisions.

## Features

- Chest X-ray image preprocessing
- CNN-based binary image classification
- Training with data augmentation
- Model evaluation using classification metrics
- Confusion matrix visualization
- Misclassification visualization
- Interactive Streamlit dashboard
- Individual image upload and analysis

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow / Keras | Deep learning |
| NumPy | Numerical operations |
| Pandas | Data handling |
| Matplotlib | Visualizations |
| Pillow | Image processing |
| Streamlit | Interactive dashboard |

## Dataset

**Dataset:** Kaggle Chest X-Ray Images (Pneumonia)

The dataset contains two image classes:

- NORMAL
- PNEUMONIA

Download the dataset from Kaggle and extract it into:

`data/raw/chest_xray/`

The preprocessing script prepares the training, validation, and test splits.

## Model Performance

Results from the current experimental test evaluation:

| Metric | Result |
|---|---:|
| Accuracy | 87.14% |
| Precision (Pneumonia) | 95.99% |
| Recall (Pneumonia) | 85.96% |
| F1 Score (Pneumonia) | 90.70% |

These metrics describe performance on this dataset and experimental split only. They do not establish clinical reliability or real-world diagnostic performance.

## Project Structure

```text
medical-image-classification/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── raw/
│   └── processed/
│
├── artifacts/
│   ├── best_model.keras
│   ├── last_model.keras
│   ├── metrics.json
│   ├── history.json
│   ├── confusion_matrix.png
│   └── misclassified.png
│
└── src/
    ├── config.py
    ├── prepare_data.py
    ├── model.py
    ├── train.py
    └── evaluate.py
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd medical-image-classification
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Prepare the dataset:

```bash
python -m src.prepare_data
```

Train the CNN:

```bash
python -m src.train
```

Evaluate the model:

```bash
python -m src.evaluate
```

Launch the dashboard:

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

The trained model must be available in the `artifacts/` directory to use the dashboard.

## Future Improvements

- Experiment with transfer learning architectures.
- Improve generalization through more robust validation.
- Add explainability techniques such as Grad-CAM.
- Improve model calibration and threshold evaluation.
- Expand evaluation across independent datasets.

## Disclaimer

This project is developed for educational and research purposes only. It is not intended for clinical use, medical diagnosis, or treatment decisions.

