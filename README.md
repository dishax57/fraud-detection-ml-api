# Credit Card Fraud Detection API

## Overview

This project implements a **machine learning-based credit card fraud detection system** with a **FastAPI backend** for real-time predictions.
It handles class imbalance using **SMOTE** and selects the best model based on **F1-score** for accurate fraud detection.

---

## Features

* Data preprocessing with scaling and feature handling
* Class imbalance handled using SMOTE
* Multiple ML models trained and compared
* Best model selection using F1-score
* REST API for real-time fraud prediction

---

## Tech Stack

* Python
* FastAPI
* Scikit-learn
* XGBoost
* Pandas, NumPy
* Imbalanced-learn (SMOTE)
* Joblib

---

## Project Structure

```
fraud-detection-project/
│
├── app/
│   └── main.py
│
├── src/
│   ├── preprocessing.py
│   ├── train_model.py
│   └── test_preprocessing.py
│
├── models/
│   └── best_model.pkl
│
├── notebooks/
│   └── eda.ipynb
│
├── data/
│   └── creditcard.csv
│
├── requirements.txt
└── README.md
```

---

## How It Works

### 1. Data Preprocessing

* Load dataset
* Scale numerical features (e.g., Amount)
* Split into training and testing sets

### 2. Handling Imbalance

* SMOTE is applied to balance fraud vs non-fraud classes

### 3. Model Training

Models used:

* Logistic Regression
* Random Forest
* XGBoost

The best model is selected based on **F1-score for fraud class**.

### 4. Model Saving

* Best model is saved using `joblib`

### 5. API Deployment

* FastAPI serves predictions via REST endpoint

---

## Installation

```bash
git clone https://github.com/your-username/credit-card-fraud-detection-api.git
cd credit-card-fraud-detection-api
pip install -r requirements.txt
```

---

## Running the API

```bash
uvicorn app.main:app --reload
```

API will run at:

```
http://127.0.0.1:8000
```

---

## API Endpoint

### POST /predict

#### Input

```json
{
  "data": [feature values]
}
```

#### Output

```json
{
  "prediction": 1,
  "result": "Fraud"
}
```

---

## Sample Output

* `0` → Not Fraud
* `1` → Fraud

---

## Key Concepts

* **Class Imbalance Problem**
* **SMOTE (Synthetic Minority Oversampling Technique)**
* **Model Evaluation using F1-score**
* **REST API deployment using FastAPI**

---

## Future Improvements

* Deploy on cloud (AWS / Render)
* Add frontend dashboard
* Use deep learning models (CNN/LSTM)
* Real-time streaming fraud detection

---

## Author

Your Name

---

## License

This project is for academic and learning purposes.
