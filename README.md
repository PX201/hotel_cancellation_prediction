# Hotel Booking Cancellation Prediction

## Overview
Hotels lose revenue when guests cancel late, because there is little time to sell the room again. This project predicts, at the moment a booking is confirmed, how likely it is to be canceled, so a reservations team can contact the riskiest bookings early. It follows the CRISP-DM process and ends with one scikit-learn Pipeline, saved for reuse.

## BLUF
- The final model (tuned Logistic Regression inside a scikit-learn Pipeline) reaches a ROC AUC of 0.760 on a random test set and 0.753 on the newest bookings (scored September to November 2016).
- With the same number of calls (the riskiest 20% of bookings), it catches about 1.6 times as many cancellations as a simple lead time rule (864 against 555) with about 29% fewer false alarms (765 against 1,074). Its call list covers 55.1% of the booked value of all cancellations.
- Three columns recorded after a booking is confirmed (`deposit_type`, `adr`, `required_car_parking_spaces`) are left out of the model. With them, the cross validated ROC AUC would rise from 0.761 to 0.800, but that part of the score would not hold in real use.
- The score is below the 0.85 ROC AUC target set at the start of the project. Even with the leaky columns, it would stay below it.
- Main limitation: last minute cancellations and no shows are hard to predict from information known at booking time (20.1% caught on the random test).

## Data
- **Source:** Hotel Booking Demand dataset (Antonio, de Almeida and Nunes, "Hotel booking demand datasets", Data in Brief, vol. 22, 2019), downloaded from Kaggle.
- **File:** `data/hotel_bookings.csv`, 119,390 bookings and 32 columns from a city hotel and a resort hotel in Portugal, arrivals from July 2015 to August 2017.
- **Target:** `is_canceled` (1 = canceled).
- **After cleaning** (exact duplicates, bookings with 0 guests and 2 extreme daily rates removed): 87,228 bookings.
- Columns known only after a booking is confirmed stay in the table for evaluation but are never model features (notebook Sections 3.1 and 3.4).
- The data states no currency, so revenue is reported as booked value without a currency symbol.

## Repository structure
```
├── README.md
├── data/
│   └── hotel_bookings.csv                          raw data
├── notebooks/
│   ├── hotel_cancellation_prediction_final.ipynb   full analysis (CRISP-DM)
│   └── hotel_cancellation_prediction.ipynb         earlier version
└── models/
    ├── hotel_cancellation_prediction_final.joblib  saved final Pipeline
    └── hotel_cancellation_pipeline.joblib          saved Pipeline of the earlier version
```

## How to run
1. Clone the repository.
2. Install the packages (versions used: Python 3.12.0, pandas 3.1.0, scikit-learn 1.9.1, matplotlib 3.11.2, joblib 1.6.0):
   `pip install pandas==3.1.0 scikit-learn==1.9.1 matplotlib==3.11.2 joblib==1.6.0 jupyter`
3. Open `notebooks/hotel_cancellation_prediction_final.ipynb` and run all cells from the top. The tuning cell takes several minutes.
4. To reuse the saved model: define `add_features` (notebook Section 3.6), then load `models/hotel_cancellation_prediction_final.joblib` with `joblib.load`. It takes the 19 feature columns of a booking and returns a cancellation risk.
