# Breast Cancer Classification using Machine Learning

A supervised machine learning project that predicts whether a tumour is malignant or benign using the Wisconsin Breast Cancer Dataset.

## Overview

This project explores and compares multiple supervised machine learning classification algorithms using Python and Scikit-learn.

The objective is to build classification models, evaluate their performance, and identify which models are most effective at distinguishing between malignant and benign tumours.

## Tech Stack

- Python 3.11
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Dataset

The project uses the built-in Wisconsin Breast Cancer Dataset provided by Scikit-learn.

- **569 observations**
- **30 numerical features**
- **2 target classes:**
  - `0` — Malignant
  - `1` — Benign

## Machine Learning Models

The following classification algorithms are implemented:

1. Logistic Regression
2. K-Nearest Neighbours (KNN)
3. Decision Tree
4. Random Forest
5. Support Vector Machine (SVM)

## Project Workflow

1. Data loading and exploration
2. Exploratory Data Analysis (EDA)
3. Data preprocessing
4. Feature scaling using StandardScaler
5. Train-test splitting
6. Model training
7. Model evaluation and comparison
8. Confusion matrix visualisation
9. Cross-validation *(upcoming)*
10. Hyperparameter tuning *(upcoming)*

## Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Malignant Class Recall

## Initial Results

Using an 80/20 train-test split, the initial results were:

| Model | Accuracy | F1-score | Malignant Recall |
|---|---:|---:|---: