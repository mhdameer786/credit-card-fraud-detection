# FraudShield (prototype)
Needs Python 3.10+. All libraries are free and open source.

    pip install -r requirements.txt
    streamlit run app.py          # dashboard
    python model.py               # train on synthetic demo data
    python model.py creditcard.csv

Free real dataset: "Credit Card Fraud Detection" (ULB Machine Learning Group) on Kaggle.
Upload it in the sidebar (large files may need: --server.maxUploadSize 300).

Method: 60/20/20 stratified split; SMOTE or undersampling on training rows only;
model and thresholds chosen on validation; metrics reported on test.

Before real banking use: time-based validation, drift monitoring, explanations for
declined customers, bias checks, encryption, access control, audit logs, regulatory review.
Risk scores come from resampled training, so they are not calibrated probabilities.
