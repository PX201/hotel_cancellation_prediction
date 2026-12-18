# Hotel Booking Cancellation Prediction

## Overview
Hotels lose revenue when guests cancel late, because there is little time to sell the room again. This project predicts, at the moment a booking is confirmed, how likely it is to be canceled, so a reservations team can contact the riskiest bookings early. It follows the CRISP-DM process and ends with one scikit-learn Pipeline, saved for reuse.

## BLUF
- The final model (tuned Gradient Boosting inside a scikit-learn Pipeline) reaches a ROC AUC of 0.835 on a random test set and 0.760 on the newest bookings (June to August 2017).
- With the same number of calls (the riskiest 20% of bookings), it catches about twice as many cancellations as a simple lead time rule (2,058 against 1,073) with about half the false alarms (905 against 1,890). Its call list covers 60.2% of the booked value of all cancellations.
- Three columns recorded after a booking is confirmed (`deposit_type`, `adr`, `required_car_parking_spaces`) are left out of the model. With them, the cross validated ROC AUC would rise from 0.833 to 0.857, but that part of the score would not hold in real use.
- Main limitation: last minute cancellations and no shows are hard to predict from information known at booking time (25.2% caught on the random test).

## Data
- **Source:** Hotel Booking Demand dataset (Antonio, de Almeida and Nunes, "Hotel booking demand datasets", Data in Brief, vol. 22, 2019), downloaded from Kaggle.
- **File:** `data/hotel_bookings.csv`, 119,390 bookings and 32 columns from a city hotel and a resort hotel in Portugal, arrivals from July 2015 to August 2017.
- **Target:** `is_canceled` (1 = canceled).
- **After cleaning** (exact duplicates, bookings with 0 guests and 2 extreme daily rates removed): 87,228 bookings.
- Columns known only after a booking is confirmed stay in the table for evaluation but are never model features (notebook Sections 3.1 and 3.3).
- The data states no currency, so revenue is reported as booked value without a currency symbol.

## Repository structure
```
├── README.md
├── data/
│   └── hotel_bookings.csv                    raw data
├── notebooks/
│   └── hotel_cancellation_prediction.ipynb   full analysis (CRISP-DM)
└── models/
    └── hotel_cancellation_pipeline.joblib    saved final Pipeline
```

## How to run
1. Clone the repository.
2. Install the packages (versions used: Python 3.12.0, pandas 3.1.0, scikit-learn 1.9.1, matplotlib 3.11.2, joblib 1.6.0):
   `pip install pandas==3.1.0 scikit-learn==1.9.1 matplotlib==3.11.2 joblib==1.6.0 jupyter`
3. Open `notebooks/hotel_cancellation_prediction.ipynb` and run all cells from the top. The tuning cell takes several minutes.
4. To reuse the saved model: define `add_features` (notebook Section 3.6), then load `models/hotel_cancellation_pipeline.joblib` with `joblib.load`. It takes the 20 feature columns of a booking and returns a cancellation risk.
