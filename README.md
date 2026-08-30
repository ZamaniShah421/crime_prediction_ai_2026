# 🇲🇾 Malaysian Crime Category Predictor

A supervised machine learning application for predicting broad crime categories using historical Malaysian crime statistics.

The application uses three classification models — K-Nearest Neighbors (KNN), Decision Tree, and Support Vector Machine (SVM) — and combines their predictions through majority voting.

The application also provides historical crime context and a breakdown of the most commonly recorded crime types for the selected location, year, and predicted category.

---

## 📌 Project Overview

This project was developed as part of a supervised machine learning coursework project.

The application allows users to enter:

- State
- District
- Year
- Number of reported crimes

The system then calculates historical crime features and uses the trained machine learning models to classify the input into one of two broad categories:

- **Assault**
- **Property**

The final prediction is determined through majority voting between the three models.

---

## 🤖 Machine Learning Models

The application uses three supervised learning classifiers:

### K-Nearest Neighbors (KNN)

Classifies an input based on the categories of nearby observations in the feature space.

### Decision Tree

Uses a sequence of decision rules to classify observations into crime categories.

### Support Vector Machine (SVM)

Finds a decision boundary that separates the crime categories based on the provided features.

### Majority Voting

Each model independently produces a prediction.

The final category is determined by the category receiving the most votes.

For example:

```text
KNN:            Property
Decision Tree:  Property
SVM:            Assault

Final Prediction: Property
Model Agreement:  2/3