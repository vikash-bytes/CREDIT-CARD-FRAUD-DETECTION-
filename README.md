# Credit Card Fraud Detection Dashboard

A Streamlit dashboard for comparing fraud predictions, investigating classification errors and exploring groups of similar transactions.

**Repository status** — This repository contains project documentation and a workflow diagram. Application code, datasets and trained models are not included.

[Read the project article on LinkedIn](https://www.linkedin.com/pulse/credit-card-fraud-detection-what-accuracy-can-hide-vikash-kumar-wrnlc/)

## How the dashboard works

![Classification and exploratory clustering workflows](workflow.png)

| Task | Method | Output |
| --- | --- | --- |
| Score transactions | Logistic regression and a neural network | Predictions for one transaction or a CSV batch |
| Compare errors | Evaluate predictions against known outcomes | Precision, recall, F1 and confusion matrices |
| Explore similarity | K-Means clustering | Groups of transactions with similar features |

## Reading the results

A false positive flags a legitimate payment. A false negative misses a fraudulent one. The dashboard shows both counts because accuracy can hide the difference when fraud is rare. Comparing models requires labeled transactions drawn from the same evaluation set.

The clustering view is exploratory. Cluster membership alone cannot establish whether a payment is fraudulent.

## Technology

Python · Streamlit · pandas · scikit-learn · TensorFlow · Keras
