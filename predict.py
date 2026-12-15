"""Shared inference for Streamlit and the terminal. Never trains a model."""
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from preprocessing import ROOT, make_features, lookup_history


def load_model():
    path = ROOT / 'models/flight_delay_model.joblib'
    if not path.exists():
        raise FileNotFoundError('Run python preprocessing.py, then python train_model.py first.')
    return joblib.load(path)


def predict_flight(airline, origin, destination, flight_date, departure_time, distance, bundle=None):
    bundle = bundle if bundle is not None else load_model()
    if origin == destination:
        raise ValueError('Departure and destination airports must be different.')
    if not np.isfinite(float(distance)) or not 0 < float(distance) <= 12000:
        raise ValueError('Flight distance must be greater than zero and at most 12,000 miles.')
    stamp = pd.Timestamp(flight_date)
    if pd.isna(stamp): raise ValueError('Choose a valid flight date.')
    hour, minute = [int(x) for x in str(departure_time).split(':')[:2]]
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError('Departure time must be HH:MM in 24-hour local time.')
    row = pd.DataFrame([{'airline': airline, 'origin': origin, 'destination': destination,
                         'flight_date': stamp, 'scheduled_hhmm': hour * 100 + minute,
                         'distance': float(distance)}])
    x = make_features(row, bundle['history'])
    probability = float(bundle['pipeline'].predict_proba(x)[0, 1])
    status = 'Delay likely' if probability >= bundle['threshold'] else 'On-time likely'
    risk = 'Low' if probability < .3 else 'Moderate' if probability < .6 else 'High'
    _, count = lookup_history(bundle['history'], 'origin', [origin], [stamp], x.global_history)
    warnings = []
    if stamp <= pd.Timestamp(bundle['training_end']):
        warnings.append('Date overlaps the model training period. This is a retrospective demonstration, not an out-of-sample forecast.')
    if not pd.Timestamp(bundle['data_start']) <= stamp <= pd.Timestamp(bundle['data_end']):
        warnings.append('Date is outside January 2024 data coverage. This is an educational extrapolation with frozen training history.')
    for key, value in [('airline', airline), ('origin', origin), ('destination', destination)]:
        if value not in bundle['options'][key]: warnings.append(f'Unseen {key}: history falls back to the earlier global rate.')
    if count[0] == 0: warnings.append('No eligible earlier departure-airport history; the fixed/global prior is used.')
    return {'status': status, 'probability': probability, 'risk': risk,
            'threshold': float(bundle['threshold']), 'model': bundle['model_name'],
            'origin_historical_delay_rate': float(x.origin_history.iloc[0]),
            'airline_historical_delay_rate': float(x.airline_history.iloc[0]),
            'origin_historical_flights': int(count[0]),
            'history_cutoff': str(min(stamp.normalize() - pd.Timedelta(days=2), pd.Timestamp(bundle['training_end'])).date()),
            'warnings': warnings}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in [('airline', 'UA'), ('origin', 'EWR'), ('destination', 'ORD'),
                          ('date', '2024-01-27'), ('time', '14:30')]:
        p.add_argument('--' + name, default=default)
    p.add_argument('--distance', type=float, default=719)
    a = p.parse_args()
    print(json.dumps(predict_flight(a.airline, a.origin, a.destination, a.date, a.time, a.distance), indent=2))


if __name__ == '__main__':
    main()
