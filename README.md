# Credit Card Fraud Detection Dashboard

A new Streamlit implementation of the portfolio project. It compares logistic regression and a small neural network implemented with NumPy, offers single and batch scoring, and shows K-Means clusters in an exploratory view.

The bundled data generator simulates fictional transactions and labels. The evaluation measures performance on held-out synthetic data.

![Dashboard workflow](workflow.png)

## Run locally

Use Python 3.11 or later. Create and activate a virtual environment, then run:

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python -m streamlit run app.py
```

Open the local link printed by Streamlit. You can download an example CSV from the scoring tab. Required columns are `amount`, `hour` (0 to 23), `transactions_last_hour`, `distance_km` and `online` (0 or 1). The batch scorer returns scores and threshold-based flags for both models.

Model comparison uses the same stratified holdout for both classifiers. Adjust the decision threshold to see how precision, recall, F1 and confusion counts change. The clusters use standardized features and are displayed separately from fraud classifications.

[Original project article](https://www.linkedin.com/pulse/credit-card-fraud-detection-what-accuracy-can-hide-vikash-kumar-wrnlc/)
