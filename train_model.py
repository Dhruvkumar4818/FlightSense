"""Compare syllabus classifiers, tune on validation, evaluate once on the last dates."""
import argparse
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn import __version__ as sklearn_version
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve, brier_score_loss)
from preprocessing import ROOT, DATA, RESULTS, CAT, NUM, FEATURES, split_dates, build_history, make_features


def metrics(y, probability, threshold):
    prediction = probability >= threshold
    return {'accuracy': float(accuracy_score(y, prediction)),
            'precision': float(precision_score(y, prediction, zero_division=0)),
            'recall': float(recall_score(y, prediction, zero_division=0)),
            'f1': float(f1_score(y, prediction, zero_division=0)),
            'roc_auc': float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else None,
            'brier_score': float(brier_score_loss(y, probability)),
            'confusion_matrix': confusion_matrix(y, prediction, labels=[0, 1]).tolist()}


def transformer():
    return ColumnTransformer([
        ('category', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                              ('encoder', OneHotEncoder(handle_unknown='infrequent_if_exist',
                                                        max_categories=20, sparse_output=False,
                                                        dtype=np.float32))]), CAT),
        ('numeric', Pipeline([('imputer', SimpleImputer(strategy='median')),
                             ('scale', StandardScaler())]), NUM)], sparse_threshold=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-train', type=int, default=120000,
                        help='Training sample size for a student laptop; 0 uses every training row.')
    args = parser.parse_args()
    d = pd.read_parquet(DATA / 'processed.parquet')
    val_start, test_start = split_dates(d)
    train = d[d.flight_date < val_start].copy()
    val = d[(d.flight_date >= val_start) & (d.flight_date < test_start)].copy()
    test = d[d.flight_date >= test_start].copy()
    history = build_history(train)
    sampled = train.sample(n=min(args.max_train or len(train), len(train)), random_state=42).sort_index()
    x_train = make_features(sampled, history); y_train = sampled.delayed
    x_val = make_features(val, history); y_val = val.delayed
    candidates = [
        ('Majority baseline', DummyClassifier(strategy='prior'), {}),
        ('Gaussian Naive Bayes', GaussianNB(var_smoothing=1e-6), {'var_smoothing': 1e-6}),
        ('Decision Tree', DecisionTreeClassifier(max_depth=6, min_samples_leaf=150,
                                               class_weight='balanced', random_state=42), {'max_depth': 6, 'min_samples_leaf': 150}),
        ('Decision Tree', DecisionTreeClassifier(max_depth=10, min_samples_leaf=100,
                                               class_weight='balanced', random_state=42), {'max_depth': 10, 'min_samples_leaf': 100}),
        ('Random Forest', RandomForestClassifier(n_estimators=60, max_depth=10, min_samples_leaf=80,
                                                class_weight='balanced_subsample', n_jobs=2, random_state=42),
         {'n_estimators': 60, 'max_depth': 10, 'min_samples_leaf': 80}),
        ('Random Forest', RandomForestClassifier(n_estimators=60, max_depth=16, min_samples_leaf=40,
                                                class_weight='balanced_subsample', n_jobs=2, random_state=42),
         {'n_estimators': 60, 'max_depth': 16, 'min_samples_leaf': 40})]
    rows = []; best = None; best_score = -1
    for name, model, params in candidates:
        start = time.time(); pipe = Pipeline([('preprocess', transformer()), ('classifier', model)])
        pipe.fit(x_train, y_train)
        probability = pipe.predict_proba(x_val)[:, 1]
        thresholds = [0.5] if name == 'Majority baseline' else np.arange(.10, .81, .025)
        threshold = float(max(thresholds, key=lambda t: (f1_score(y_val, probability >= t, zero_division=0), t)))
        result = metrics(y_val, probability, threshold)
        row = {'model': name, 'parameters': json.dumps(params), 'threshold': threshold,
               **{k: v for k, v in result.items() if k != 'confusion_matrix'},
               'confusion_matrix': json.dumps(result['confusion_matrix']),
               'fit_and_validation_seconds': round(time.time() - start, 2)}
        rows.append(row); print(json.dumps(row), flush=True)
        # Baseline is compared honestly but is not a candidate for the deployed classifier.
        if name != 'Majority baseline' and result['f1'] > best_score:
            best_score = result['f1']; best = (name, params, threshold, pipe, result)
    name, params, threshold, pipe, validation_metrics = best
    RESULTS.mkdir(exist_ok=True); (ROOT / 'models').mkdir(exist_ok=True)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(RESULTS / 'validation_comparison.csv', index=False)
    # Explain on validation data, before opening the test features or labels.
    explanation = x_val.sample(n=min(2500, len(x_val)), random_state=42)
    explanation_y = y_val.to_numpy()[explanation.index]
    importance = permutation_importance(pipe, explanation, explanation_y, scoring='roc_auc',
                                        n_repeats=3, random_state=42, n_jobs=1)
    factors = pd.DataFrame({'feature': FEATURES, 'importance': importance.importances_mean,
                            'std': importance.importances_std}).sort_values('importance', ascending=False)
    factors.to_csv(RESULTS / 'feature_importance.csv', index=False)
    # Final untouched chronological holdout: only selected model and baseline are evaluated.
    x_test = make_features(test, history); y_test = test.delayed
    probability = pipe.predict_proba(x_test)[:, 1]
    final_metrics = metrics(y_test, probability, threshold)
    baseline_probability = np.full(len(test), y_train.mean())
    baseline_metrics = metrics(y_test, baseline_probability, .5)
    fpr, tpr, _ = roc_curve(y_test, probability)
    pd.DataFrame({'false_positive_rate': fpr, 'true_positive_rate': tpr}).to_csv(RESULTS / 'roc_curve.csv', index=False)
    output = test[['flight_date', 'airline', 'origin', 'destination', 'scheduled_hhmm', 'distance', 'delayed']].copy()
    output['delay_probability'] = probability
    output['prediction'] = (probability >= threshold).astype(int)
    output.head(200).to_csv(RESULTS / 'sample_predictions.csv', index=False)
    spans = {}
    for label, part in [('train', train), ('validation', val), ('test', test)]:
        spans[label] = {'rows': len(part), 'start': str(part.flight_date.min().date()),
                        'end': str(part.flight_date.max().date()), 'delay_rate': float(part.delayed.mean())}
    report = {'selected_model': name, 'parameters': params, 'threshold': threshold,
              'selection_reason': 'Highest validation F1 among non-baseline candidates after a small parameter and threshold search. F1 balances missed delays and false alarms under class imbalance. The final test was not used for selection.',
              'validation': validation_metrics, 'test': final_metrics, 'test_baseline': baseline_metrics,
              'splits': spans, 'training_sample_rows': len(sampled), 'random_seed': 42,
              'history_policy': 'Training reference only; cumulative labels at least two calendar days before each query. Validation/test labels never update histories. Smoothing strength 20; fixed initial prior 0.20.',
              'sklearn_version': sklearn_version,
              'probability_note': 'Raw model probabilities, not calibrated or live operational forecasts. Risk categories describe probability only; the classification uses the validation-tuned threshold.'}
    (RESULTS / 'metrics.json').write_text(json.dumps(report, indent=2))
    bundle = {'pipeline': pipe, 'history': history, 'threshold': threshold, 'model_name': name,
              'training_end': str(train.flight_date.max().date()),
              'data_start': str(d.flight_date.min().date()), 'data_end': str(d.flight_date.max().date()),
              'options': {c: sorted(train[c].unique().tolist()) for c in CAT},
              'route_distances': train.groupby(['origin', 'destination']).distance.median().reset_index(),
              'sklearn_version': sklearn_version}
    joblib.dump(bundle, ROOT / 'models/flight_delay_model.joblib', compress=3)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    im = ax[0].imshow(final_metrics['confusion_matrix'], cmap='Blues')
    for i in range(2):
        for j in range(2): ax[0].text(j, i, str(final_metrics['confusion_matrix'][i][j]), ha='center')
    ax[0].set(xticks=[0, 1], yticks=[0, 1], xlabel='Predicted', ylabel='Actual', title='Test confusion matrix')
    ax[1].plot(fpr, tpr, label=f"AUC = {final_metrics['roc_auc']:.3f}", color='#1684b5')
    ax[1].plot([0, 1], [0, 1], '--', color='grey'); ax[1].legend()
    ax[1].set(xlabel='False positive rate', ylabel='True positive rate', title='Test ROC curve')
    fig.tight_layout(); fig.savefig(RESULTS / 'test_evaluation.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    a = factors.sort_values('importance'); ax.barh(a.feature, a.importance, xerr=a['std'], color='#1684b5')
    ax.set(xlabel='Decrease in validation ROC-AUC when permuted', title='Validation permutation importance')
    fig.tight_layout(); fig.savefig(RESULTS / 'feature_importance.png', dpi=150); plt.close(fig)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
