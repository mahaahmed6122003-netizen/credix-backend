CREDIX Python ML API

This backend loads credix_model.pkl and exposes:
GET  /          API status
GET  /health    Health check
POST /predict   Loan prediction

Deploy this folder as a Python web service on Render.
Build command: pip install -r requirements.txt
Start command: gunicorn app:app

The scikit-learn version is pinned to 1.6.1, matching the version stored in the uploaded model.

After deployment, copy the service URL. In the CREDIX website, open Loan Prediction,
select "Python ML API", and enter: https://YOUR-SERVICE.onrender.com/predict
Then submit the form. Do not use Demo Preview for real model predictions.
