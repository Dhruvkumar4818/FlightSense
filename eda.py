"""Reproducible EDA in a normal Python script; no notebooks required."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from preprocessing import DATA, RESULTS


def main():
    d = pd.read_parquet(DATA / 'processed.parquet')
    RESULTS.mkdir(exist_ok=True)
    sns.set_theme(style='whitegrid', palette=['#1684b5', '#d19a29'])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    sns.countplot(data=d, x='delayed', ax=ax[0]); ax[0].set_title('Departure delay: 15+ minutes')
    sns.histplot(d.distance, bins=40, ax=ax[1]); ax[1].set_title('Flight distance (miles)')
    sns.histplot(d.delay_minutes.clip(-30, 180), bins=45, ax=ax[2])
    ax[2].set_title('Delay minutes (display clipped -30 to 180)')
    fig.tight_layout(); fig.savefig(RESULTS / 'distributions.png', dpi=150); plt.close(fig)
    summaries = {}
    for key in ['airline', 'origin', 'destination', 'hour', 'month', 'flight_date']:
        a = d.groupby(key).agg(flights=('delayed', 'size'), delay_rate=('delayed', 'mean'),
                              average_delay=('delay_minutes', 'mean')).reset_index()
        a.to_csv(RESULTS / f'{key}_summary.csv', index=False)
        summaries[key] = a
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    for key, axis in [('airline', ax[0, 0]), ('origin', ax[0, 1])]:
        a = summaries[key].sort_values('flights', ascending=False).head(15).sort_values('delay_rate')
        axis.barh(a[key], a.delay_rate * 100, color='#1684b5')
        axis.set_title(f'{key.title()} delay rate: busiest 15'); axis.set_xlabel('Delayed (%)')
    for key, axis in [('hour', ax[1, 0]), ('flight_date', ax[1, 1])]:
        a = summaries[key]; axis.plot(a[key], a.delay_rate * 100, color='#1684b5')
        axis.set_title(f'Delay rate by {key}'); axis.set_ylabel('Delayed (%)')
        if key == 'flight_date': axis.tick_params(axis='x', rotation=30)
    fig.tight_layout(); fig.savefig(RESULTS / 'performance_trends.png', dpi=150); plt.close(fig)
    corr = d[['distance', 'hour', 'delay_minutes', 'delayed']].corr()
    fig, ax = plt.subplots(figsize=(7, 5)); sns.heatmap(corr, annot=True, cmap='Blues', ax=ax)
    ax.set_title('Descriptive correlations (delay minutes is outcome-only)')
    fig.tight_layout(); fig.savefig(RESULTS / 'correlations.png', dpi=150); plt.close(fig)
    a = summaries['flight_date'].sort_values('delay_rate', ascending=False).iloc[0]
    q1, q3 = d.delay_minutes.quantile([.25, .75]); bound = q3 + 1.5 * (q3 - q1)
    findings = {'highest_delay_date': str(a.flight_date.date()), 'highest_date_delay_rate': float(a.delay_rate),
                'delay_iqr_upper_bound': float(bound), 'delay_outlier_rows': int(d.delay_minutes.gt(bound).sum()),
                'outlier_policy': 'Investigated but retained: severe delays are genuine outcomes. No outcome is used as a predictor.',
                'monthly_limitation': 'Only January 2024 is present. Monthly summary is descriptive; no seasonal comparison is possible.'}
    (RESULTS / 'eda_findings.json').write_text(json.dumps(findings, indent=2))
    print(json.dumps(findings, indent=2))


if __name__ == '__main__':
    main()
