# Breast Cancer Classification Using Machine Learning

A supervised machine learning project that predicts whether a breast tumour is **malignant or benign** using the Wisconsin Breast Cancer dataset.

## Overview

This project implements and compares five machine learning classification algorithms:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Decision Tree
- Random Forest

The project covers data exploration, preprocessing, model training, cross-validation, hyperparameter tuning and evaluation.

## Tech Stack

- Python 3.11
- NumPy, Pandas
- Matplotlib, Seaborn
- Scikit-learn
- Jupyter Notebook

## Dataset

- **569 observations**
- **30 numerical features**
- **Target:** Malignant (0) or Benign (1)
- Source: Scikit-learn's built-in Wisconsin Breast Cancer dataset.

## Workflow

1. **Exploratory Data Analysis:** Inspected features, descriptive statistics, missing values and class distribution.
2. **Preprocessing:** Separated features and target, performed an 80/20 train-test split and applied StandardScaler.
3. **Model Training:** Trained five classification algorithms.
4. **Cross-Validation:** Used 5-fold Stratified Cross-Validation to evaluate model stability.
5. **Pipelines:** Combined preprocessing and model training using Scikit-learn Pipelines.
6. **Hyperparameter Tuning:** Used GridSearchCV to optimise model parameters, prioritising malignant recall.
7. **Evaluation:** Compared accuracy, precision, recall, F1-score and confusion matrices.

## Final Model Performance

| Model | Accuracy | Malignant Precision | Malignant Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | **98.25%** | 97.62% | **97.62%** | **97.62%** |
| KNN | 96.49% | 97.50% | 92.86% | 95.12% |
| SVM | 94.74% | 89.13% | **97.62%** | 93.18% |
| Decision Tree | 87.72% | 76.92% | 95.24% | 85.11% |
| Random Forest | 95.61% | 95.12% | 92.86% | 93.98% |

*Precision, recall and F1-score refer to the malignant class.*

## Hyperparameter Tuning

GridSearchCV was used to identify the best hyperparameters for each model, using 5-fold cross-validation and malignant recall as the optimisation metric.

| Model | Best Cross-Validation Malignant Recall |
|---|---:|
| Logistic Regression | 96.47% |
| SVM | 96.47% |
| Random Forest | 95.88% |
| KNN | 94.71% |
| Decision Tree | 93.53% |

## Conclusion

Logistic Regression achieved the best overall test performance, with **98.25% accuracy and 97.62% malignant recall**.

SVM achieved the same malignant recall but had lower accuracy and precision. Logistic Regression therefore provided the strongest overall balance among the models evaluated.

This project provided practical experience with classification algorithms, feature scaling, cross-validation, pipelines, hyperparameter tuning and model evaluation.

## Project Structure

```text
breast-cancer-classification-ml/
├── breast_cancer_classification.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## How to Run

```bash
git clone https://github.com/TheNeonWolf/breast-cancer-classification-ml.git
cd breast-cancer-classification-ml
pip install -r requirements.txt
jupyter notebook
```

Open `breast_cancer_classification.ipynb` and run the cells.

## Author

**Mohan Krishna Ghanta**

GitHub: [TheNeonWolf](https://github.com/TheNeonWolf)

---

*This is an educational project and is not intended for clinical diagnosis or medical decision-making.*