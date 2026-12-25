# Used car price estimator

A Streamlit web app that estimates the price of a used car in Pakistan. The price comes from a scikit-learn Random Forest model.

**Live app:** https://autovaluate-pk.streamlit.app

## How it works

1. **Data:** `data/used_cars.csv` holds 10,589 PakWheels listings. `check_data.py` prints its size, columns and missing values.
2. **Training:** `train.py` removes 774 listings with flagged prices. It trains on 7,852 of the rest and keeps 1,963 for testing.
3. **Settings:** a random search with 5-fold cross-validation picks the best settings.
4. **App:** `app.py` loads the saved model, `car_price_pipeline.joblib`, and shows the estimated price.

## Results on the test listings

| R² | MAE | RMSE |
|---|---|---|
| 0.9512 | PKR 293,733 | PKR 489,142 |

## Run the app

Use Python 3.14 on Windows:

```
py -3.14 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501.

## Train again (optional)

```
python train.py
```

This replaces `car_price_pipeline.joblib`.
