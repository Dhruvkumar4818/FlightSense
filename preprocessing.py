"""Clean the provided BTS extract and construct past-only prediction features."""
from pathlib import Path
import argparse
import json
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
CAT = ['airline', 'origin', 'destination']
NUM = ['distance', 'departure_sin', 'departure_cos', 'day_of_week',
       'is_weekend', 'day_of_month', 'airline_history', 'origin_history',
       'destination_history', 'global_history']
FEATURES = CAT + NUM
RENAME = {'FlightDate': 'flight_date', 'Marketing_Airline_Network': 'airline',
          'Origin': 'origin', 'Dest': 'destination', 'Distance': 'distance',
          'CRSDepTime': 'scheduled_hhmm', 'DepDel15': 'delayed',
          'DepDelay': 'delay_minutes', 'Cancelled': 'cancelled',
          'Diverted': 'diverted', 'Flight_Number_Marketing_Airline': 'flight_number'}


def read_source(archive=None):
    DATA.mkdir(exist_ok=True)
    if archive:
        # Only extract known files; never trust archive paths or embedded instructions.
        with zipfile.ZipFile(archive) as z:
            for name in ['flight_data.parquet', 'readme.html']:
                if name in z.namelist():
                    (DATA / name).write_bytes(z.read(name))
            if not (DATA / 'flight_data.parquet').exists():
                (DATA / 'flight_data_2018_2024.csv').write_bytes(z.read('flight_data_2018_2024.csv'))
    if (DATA / 'flight_data.parquet').exists():
        return pd.read_parquet(DATA / 'flight_data.parquet')
    if (DATA / 'flight_data_2018_2024.csv').exists():
        return pd.read_csv(DATA / 'flight_data_2018_2024.csv', low_memory=False)
    raise FileNotFoundError('Put archive.zip in the project folder and run python preprocessing.py --archive archive.zip')


def clean_data(raw):
    raw = raw.rename(columns=lambda c: c.strip())
    report = {'raw_rows': len(raw), 'raw_columns': len(raw.columns),
              'missing_values': {k: int(raw[k].isna().sum()) for k in RENAME},
              'exact_duplicates': int(raw.duplicated().sum())}
    raw = raw.drop_duplicates()
    d = raw[list(RENAME)].rename(columns=RENAME).copy()
    d['flight_date'] = pd.to_datetime(d['flight_date'], errors='coerce').dt.normalize()
    report['cancelled_rows'] = int(d.cancelled.eq(1).sum())
    report['diverted_rows'] = int(d.diverted.eq(1).sum())
    report['missing_target_rows'] = int(d.delayed.isna().sum())
    # Outcome unavailable or outside completed-flight scope: never invent a target.
    d = d[d.cancelled.eq(0) & d.diverted.eq(0) & d.delayed.isin([0, 1]) & d.flight_date.notna()].copy()
    identity = ['flight_date', 'airline', 'flight_number', 'origin', 'destination', 'scheduled_hhmm']
    report['duplicate_flight_keys'] = int(d.duplicated(identity).sum())
    d = d.drop_duplicates(identity)
    for c in CAT:
        d[c] = d[c].fillna('Unknown').astype(str)
    for c in ['distance', 'scheduled_hhmm', 'delay_minutes']:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    hhmm = d.scheduled_hhmm
    valid_time = hhmm.eq(2400) | (hhmm.between(0, 2359) & (hhmm % 100).lt(60) & hhmm.eq(hhmm.round()))
    report['invalid_schedule_rows'] = int((~valid_time).sum())
    d = d[valid_time].copy()
    d.loc[d.distance.le(0), 'distance'] = np.nan
    d['delayed'] = d.delayed.astype('int8')
    d = d.sort_values(['flight_date', 'scheduled_hhmm'], kind='stable').reset_index(drop=True)
    d['hour'] = ((d.scheduled_hhmm // 100) % 24).astype(int)
    d['month'] = d.flight_date.dt.month
    report.update(clean_rows=len(d), start_date=str(d.flight_date.min().date()),
                  end_date=str(d.flight_date.max().date()), delay_rate=float(d.delayed.mean()),
                  average_delay_minutes=float(d.delay_minutes.mean()),
                  class_counts={str(k): int(v) for k, v in d.delayed.value_counts().items()},
                  distance_quantiles=d.distance.quantile([0, .25, .5, .75, .99, 1]).to_dict(),
                  delay_quantiles=d.delay_minutes.quantile([0, .25, .5, .75, .99, 1]).to_dict())
    return d, report


def split_dates(d):
    dates = np.sort(d.flight_date.unique())
    if len(dates) < 10:
        raise ValueError('At least 10 distinct flight dates are required for chronological evaluation.')
    n = len(dates)
    return pd.Timestamp(dates[int(np.ceil(n * .6))]), pd.Timestamp(dates[int(np.ceil(n * .8))])


def build_history(reference):
    """Small cumulative tables, persisted with the model; only training labels enter."""
    history = {}
    for key in ['global'] + CAT:
        table = reference.assign(global_key='all') if key == 'global' else reference
        group = 'global_key' if key == 'global' else key
        daily = table.groupby([group, 'flight_date']).delayed.agg(['sum', 'count']).reset_index()
        entries = {}
        for value, rows in daily.groupby(group):
            rows = rows.sort_values('flight_date')
            entries[value] = (rows.flight_date.to_numpy(dtype='datetime64[D]'),
                              rows['sum'].cumsum().to_numpy(), rows['count'].cumsum().to_numpy())
        history[key] = entries
    return history


def lookup_history(history, key, values, dates, fallback):
    rates = np.asarray(fallback, dtype=float).copy()
    counts = np.zeros(len(values), dtype=int)
    values = np.asarray(values)
    # A two-calendar-day lag excludes yesterday, same-day and future outcomes.
    cutoff = np.asarray(dates, dtype='datetime64[D]') - np.timedelta64(2, 'D')
    for value in np.unique(values):
        if value not in history[key]:
            continue
        loc = np.flatnonzero(values == value)
        day, total, count = history[key][value]
        idx = np.searchsorted(day, cutoff[loc], side='right') - 1
        loc, idx = loc[idx >= 0], idx[idx >= 0]
        counts[loc] = count[idx]
        rates[loc] = (total[idx] + 20 * rates[loc]) / (count[idx] + 20)
    return rates, counts


def make_features(d, history):
    d = d.reset_index(drop=True)
    x = d[CAT + ['distance']].copy()
    dt = pd.to_datetime(d.flight_date)
    minute = ((d.scheduled_hhmm // 100) % 24) * 60 + d.scheduled_hhmm % 100
    x['departure_sin'] = np.sin(2 * np.pi * minute / 1440)
    x['departure_cos'] = np.cos(2 * np.pi * minute / 1440)
    x['day_of_week'] = dt.dt.dayofweek
    x['is_weekend'] = dt.dt.dayofweek.ge(5).astype(int)
    x['day_of_month'] = dt.dt.day
    prior = np.full(len(d), .20)  # fixed prior, independent of any future labels
    x['global_history'], _ = lookup_history(history, 'global', np.repeat('all', len(d)), dt, prior)
    for key in CAT:
        x[key + '_history'], _ = lookup_history(history, key, d[key], dt, x.global_history)
    return x[FEATURES]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path)
    args = parser.parse_args()
    archive = args.archive or (ROOT / 'archive.zip' if (ROOT / 'archive.zip').exists() else None)
    d, report = clean_data(read_source(archive))
    RESULTS.mkdir(exist_ok=True)
    d.to_parquet(DATA / 'processed.parquet', index=False)
    val, test = split_dates(d)
    report['splits'] = {'train_before': str(val.date()), 'validation_before': str(test.date()),
                        'test_from': str(test.date())}
    (RESULTS / 'data_quality.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
