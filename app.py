"""FlightSense: aviation analytics and saved-model inference with Streamlit."""
import base64
from datetime import date, time
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from preprocessing import ROOT, DATA, RESULTS
from predict import load_model, predict_flight

st.set_page_config(page_title='FlightSense | Flight Delay Prediction', page_icon='assets/background.jpg', layout='wide')
st.markdown('<style>' + (ROOT / 'assets/style.css').read_text() + '</style>', unsafe_allow_html=True)


@st.cache_data
def read_data():
    # Load only dashboard fields; categorical codes keep hosted memory use modest.
    columns = ['flight_date', 'airline', 'origin', 'hour', 'month', 'delayed', 'delay_minutes']
    d = pd.read_parquet(DATA / 'processed.parquet', columns=columns)
    for column in ['airline', 'origin']:
        d[column] = d[column].astype('category')
    return d


@st.cache_resource
def saved_model():
    return load_model()


@st.cache_data
def report(name):
    return json.loads((RESULTS / name).read_text())


@st.cache_data
def hero_image():
    return base64.b64encode((ROOT / 'assets/aviation-3d.png').read_bytes()).decode()


def chart(fig):
    fig.update_layout(template='plotly_dark', font=dict(family='Arial', color='#d6e2e8', size=12),
                      paper_bgcolor='#102737', plot_bgcolor='#102737',
                      margin=dict(l=10, r=15, t=45, b=25), height=330)
    fig.update_xaxes(gridcolor='#284351', zerolinecolor='#46606c')
    fig.update_yaxes(gridcolor='#284351', zerolinecolor='#46606c')
    st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})


def heading(kicker, title, description):
    st.markdown(f'<div class="section-label">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="intro">{description}</p>', unsafe_allow_html=True)


def go_predict():
    st.session_state['navigation'] = 'Predict Flight'


def stats(d):
    cols = st.columns(4)
    cols[0].metric('Flights analyzed', f'{len(d):,}')
    cols[1].metric('Departure delay rate', f'{d.delayed.mean():.1%}')
    cols[2].metric('Average departure delay', f'{d.delay_minutes.mean():.1f} min')
    cols[3].metric('Departure airports', f'{d.origin.nunique():,}')


def importance_chart():
    a = pd.read_csv(RESULTS / 'feature_importance.csv').sort_values('importance').tail(10)
    chart(px.bar(a, x='importance', y='feature', orientation='h', error_x='std',
                 title='What influences the model?', color_discrete_sequence=['#75b7b7'],
                 labels={'importance': 'Decrease in validation ROC-AUC', 'feature': ''}))
    st.caption('Permutation importance on validation data. Correlated features can share importance. These associations do not establish causes.')


def home():
    st.markdown('''<section class="hero">
    <div class="hero-copy"><div class="eyebrow">A clearer view before departure</div>
    <h1>FlightSense</h1><h2>Flight Delay Prediction<br>and Aviation Analytics</h2>
    <p>Make sense of the journey ahead. Explore departure patterns and discover the signals behind flight delay risk.</p>
    <div class="hero-meta"><span>JANUARY 2024</span>HISTORICAL AVIATION INSIGHTS</div>
    </div></section>''', unsafe_allow_html=True)
    left, right = st.columns([1, 3], vertical_alignment='center')
    left.button('Predict Flight', type='primary', on_click=go_predict, width='stretch')
    right.caption('US domestic flight records · January 2024 · Departure delay = 15 minutes or more')
    d = read_data(); stats(d)
    st.markdown('<div class="section-label">FROM FLIGHT DETAILS TO INSIGHT</div>', unsafe_allow_html=True)
    st.header('Know the pattern. Understand the risk.')
    cols = st.columns(3)
    for col, number, title, text in zip(cols, ['01', '02', '03'],
        ['Choose your flight', 'Read the delay signal', 'Explore the wider picture'],
        ['Enter the airline, route, local departure schedule and distance.',
         'A saved classification model combines schedule patterns with earlier delay history.',
         'Compare airlines, airports and times, then review the evidence behind the model.']):
        col.markdown(f'<section class="step"><span>{number}</span><h3>{title}</h3><p>{text}</p></section>', unsafe_allow_html=True)
    st.caption('University project · January 2024 data only. Predictions are educational estimates; no live weather or flight status feed is connected.')


def prediction():
    heading('DEPARTURE INTELLIGENCE', 'Predict your flight',
            'Enter the scheduled flight details to estimate the chance of departing at least 15 minutes late.')
    b = saved_model()
    st.caption('For a prediction within the evaluated time period, choose January 26–31, 2024. Other dates are allowed with a coverage notice.')
    with st.form('flight_form'):
        st.subheader('Flight details')
        a, c, e = st.columns(3)
        airlines = b['options']['airline']; origins = b['options']['origin']; destinations = b['options']['destination']
        airline = a.selectbox('Airline (marketing carrier)', airlines, index=airlines.index('UA') if 'UA' in airlines else 0)
        origin = c.selectbox('Departure airport', origins, index=origins.index('EWR') if 'EWR' in origins else 0)
        destination = e.selectbox('Destination airport', destinations, index=destinations.index('ORD') if 'ORD' in destinations else 0)
        a, c, e = st.columns(3)
        flight_date = a.date_input('Flight date', value=date(2024, 1, 27), min_value=date(2024, 1, 1), max_value=date(2030, 12, 31))
        departure = c.time_input('Scheduled departure (local time)', value=time(14, 30))
        distance = e.number_input('Flight distance (miles)', min_value=1.0, max_value=12000.0, value=719.0, step=1.0)
        st.caption('Use the scheduled local departure time and route distance, not the actual departure time. Airline and airport codes come from the training data.')
        submitted = st.form_submit_button('Estimate delay risk', type='primary', width='stretch')
    if submitted:
        try:
            r = predict_flight(airline, origin, destination, flight_date, departure.strftime('%H:%M'), distance, b)
            st.session_state['last_prediction'] = {'result': r, 'route': f'{origin} → {destination}',
                                                  'date': str(flight_date), 'time': departure.strftime('%H:%M'),
                                                  'airline': airline, 'distance': distance}
        except ValueError as exc:
            st.session_state.pop('last_prediction', None); st.error(str(exc))
    if 'last_prediction' not in st.session_state:
        return
    entry = st.session_state['last_prediction']; r = entry['result']
    st.caption(f"Last submitted flight: {entry['airline']} · {entry['route']} · {entry['date']} at {entry['time']}")
    st.markdown(f'''<section class="result {r['risk'].lower()}"><div class="eyebrow" style="color:inherit">{r['risk']} delay risk</div>
    <h3>{r['status']}</h3><div class="probability">{r['probability']:.1%}</div><p>Estimated probability of a departure delay of 15+ minutes</p></section>''', unsafe_allow_html=True)
    a, c, e = st.columns(3)
    a.metric('Earlier airline delay rate', f"{r['airline_historical_delay_rate']:.1%}")
    c.metric('Earlier airport delay rate', f"{r['origin_historical_delay_rate']:.1%}")
    e.metric('Earlier airport flights', f"{r['origin_historical_flights']:,}")
    st.caption(f"History through {r['history_cutoff']} (smoothed, training records only). Model: {r['model']}. Classification threshold: {r['threshold']:.1%}.")
    st.caption('Risk bands: low below 30%, moderate 30–60%, high 60% or above. The classification threshold is tuned separately for F1, so a moderate risk can still produce “Delay likely”. Probabilities are not calibrated.')
    for warning in r['warnings']: st.warning(warning)
    route = b['route_distances']
    route = route[(route.origin == entry['route'].split(' → ')[0]) & (route.destination == entry['route'].split(' → ')[1])]
    if route.empty:
        st.warning('This route was not present in training. The estimate extrapolates from individual airline and airport patterns.')
    else:
        st.caption(f"Training-data median distance for this route: {route.distance.iloc[0]:,.0f} miles. Submitted distance: {entry['distance']:,.0f} miles.")
    st.download_button('Download prediction (JSON)', json.dumps(entry, indent=2), 'flightsense_prediction.json', 'application/json')


def analytics():
    heading('THE AVIATION PICTURE', 'Flight analytics',
            'Explore completed flights in the supplied January 2024 extract. Filters update the descriptive charts below.')
    d = read_data()
    with st.expander('Filter flight records', expanded=True):
        a, b, c = st.columns([1, 1, 1.4])
        airlines = a.multiselect('Airlines', sorted(d.airline.unique()))
        airports = b.multiselect('Departure airports', sorted(d.origin.unique()))
        period = c.date_input('Date range', value=(d.flight_date.min().date(), d.flight_date.max().date()),
                              min_value=d.flight_date.min().date(), max_value=d.flight_date.max().date())
    if airlines: d = d[d.airline.isin(airlines)]
    if airports: d = d[d.origin.isin(airports)]
    if len(period) != 2:
        st.info('Choose both a start and end date.'); return
    d = d[d.flight_date.between(pd.Timestamp(period[0]), pd.Timestamp(period[1]))]
    if d.empty: st.info('No flights match these filters.'); return
    stats(d)
    left, right = st.columns(2)
    for key, title, column in [('airline', 'Airline departure delay rate', left), ('origin', 'Busiest departure airports', right)]:
        a = d.groupby(key, observed=True).delayed.agg(['mean', 'size']).reset_index().nlargest(12, 'size').sort_values('mean')
        a['delay_percent'] = a['mean'] * 100
        with column:
            chart(px.bar(a, x='delay_percent', y=key, orientation='h', title=title,
                         hover_data=['size'], color_discrete_sequence=['#75b7b7'],
                         labels={'delay_percent': 'Delayed (%)', key: '', 'size': 'Flights'}))
    left, right = st.columns(2)
    for key, title, column in [('hour', 'Delay patterns by scheduled hour', left), ('flight_date', 'Daily departure delay trend', right)]:
        a = d.groupby(key, observed=True).delayed.mean().reset_index(); a['delay_percent'] = a.delayed * 100
        with column:
            chart(px.line(a, x=key, y='delay_percent', markers=True, title=title,
                          labels={key: 'Local departure hour' if key == 'hour' else 'Flight date', 'delay_percent': 'Delayed (%)'},
                          color_discrete_sequence=['#75b7b7']))
    left, right = st.columns(2)
    with left:
        a = d.groupby('month').delayed.agg(['mean', 'size']).reset_index(); a['delay_percent'] = a['mean'] * 100
        a['month_label'] = a.month.map({1: 'January 2024'})
        chart(px.bar(a, x='month_label', y='delay_percent', title='Monthly coverage',
                     labels={'month_label': '', 'delay_percent': 'Delayed (%)'}, color_discrete_sequence=['#75b7b7']))
        st.caption('Only one month is supplied. This chart cannot establish a seasonal pattern.')
    with right: importance_chart()
    busiest = d.groupby('flight_date').delayed.mean().idxmax()
    st.info(f"Within the current filters, {busiest:%d %B} had the highest delay share ({d.loc[d.flight_date.eq(busiest), 'delayed'].mean():.1%}). Airport comparisons show the busiest airports by flight count; small samples can be unstable.")
    st.caption('Average delay includes early departures as negative minutes. Cancelled and diverted flights are excluded. The model-importance chart is fixed validation evidence and does not change with dashboard filters.')


def performance():
    heading('MEASURED, NOT ASSUMED', 'Model performance',
            'Validation selects the model. A later, untouched period measures how well it generalizes.')
    r = report('metrics.json')
    st.subheader(r['selected_model'])
    st.write(r['selection_reason'])
    st.caption(f"Training sample: {r['training_sample_rows']:,} flights. History uses all eligible training records. Decision threshold: {r['threshold']:.1%}.")
    st.subheader('Chronological evaluation')
    st.dataframe(pd.DataFrame(r['splits']).T, width='stretch')
    st.subheader('Validation comparison and tuning')
    compare = pd.read_csv(RESULTS / 'validation_comparison.csv')
    st.dataframe(compare.style.format({key: '{:.3f}' for key in ['threshold', 'accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'brier_score']}), hide_index=True, width='stretch')
    st.caption('Every row is a fitted candidate. Parameter settings and decision thresholds were compared using validation F1. The baseline retains its 0.50 threshold.')
    st.subheader('Final test results')
    columns = st.columns(5)
    for column, key in zip(columns, ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']):
        column.metric(key.replace('_', ' ').upper(), f"{r['test'][key]:.3f}")
    st.caption(f"Majority baseline on test: accuracy {r['test_baseline']['accuracy']:.3f}, F1 {r['test_baseline']['f1']:.3f}. Raw-probability Brier score: {r['test']['brier_score']:.3f} (lower is better).")
    left, right = st.columns(2)
    with left:
        matrix = r['test']['confusion_matrix']
        chart(px.imshow(matrix, x=['On time', 'Delayed'], y=['On time', 'Delayed'], text_auto=True,
                        color_continuous_scale='Blues', title='Test confusion matrix',
                        labels={'x': 'Predicted status', 'y': 'Actual status', 'color': 'Flights'}))
    with right:
        a = pd.read_csv(RESULTS / 'roc_curve.csv')
        fig = go.Figure(go.Scatter(x=a.false_positive_rate, y=a.true_positive_rate, mode='lines',
                                   name=f"Model AUC {r['test']['roc_auc']:.3f}", line_color='#d2ba90'))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Chance', line=dict(color='#a7b5c3', dash='dash')))
        fig.update_layout(title='Test ROC curve', xaxis_title='False positive rate', yaxis_title='True positive rate'); chart(fig)
    importance_chart()
    st.info('January-only data and a short holdout limit generalization. Weather, congestion and real-time aircraft rotation are unavailable. F1 tuning can increase false alarms and reduce accuracy relative to a majority baseline. Review all metrics together.')
    st.download_button('Download evaluation report', json.dumps(r, indent=2), 'flightsense_metrics.json', 'application/json')


def about():
    heading('PROJECT 19 · INT234', 'About FlightSense',
            'A practical undergraduate project in predictive analytics, Python and aviation data exploration.')
    st.subheader('The problem')
    st.write('Flight delays affect passenger connections, airport planning and airline operations. FlightSense treats departure delay as a binary classification problem: delayed means 15 minutes or more after scheduled departure. It offers historical risk estimates and descriptive comparisons for planning and learning.')
    st.subheader('The supplied data')
    q = report('data_quality.json')
    st.write(f"The supplied archive contains {q['raw_rows']:,} records with 120 original columns. After excluding cancellations, diversions and unavailable outcomes, {q['clean_rows']:,} completed flights remain. Both CSV and Parquet cover January 1–31, 2024, despite the CSV filename mentioning 2018–2024.")
    st.write('The internal data dictionary attributes the extract to the US DOT Bureau of Transportation Statistics TranStats Marketing Carrier On-Time Performance table. The original download URL and redistributor license were not provided. This is not a live flight-tracking service.')
    st.subheader('How the model works')
    st.write('Inputs are marketing airline, origin, destination, scheduled local departure time, date and distance. Time is encoded cyclically; weekday, weekend and day-of-month features describe schedule patterns. Airline and airport histories use smoothed cumulative delay rates with a two-day lag, calculated from training records only.')
    st.write('Missing predictor values are imputed within a scikit-learn pipeline. Categorical values are one-hot encoded, rare airports are grouped, and numeric features are standardized. Actual departure time, actual delay, delay causes and other post-flight measurements never enter the model.')
    st.subheader('Syllabus alignment')
    st.table(pd.DataFrame([
        ['Unit I', 'Data understanding, cleaning, distributions, relationships and encoding'],
        ['Unit II', 'Naive Bayes and Decision Tree classification'],
        ['Unit VI', 'Random Forest, parameter tuning and model evaluation']], columns=['Syllabus unit', 'Implementation']))
    st.caption('The syllabus describes R in preprocessing; this implementation uses Python as requested. Regression, clustering, neural networks and SVM are omitted because they add unnecessary scope to this classification task.')
    st.subheader('Boundaries and interpretation')
    st.write('Probabilities are raw model estimates and have not been calibrated. Predictions for later dates reuse frozen January training history and should be treated as educational extrapolation. The model predicts departure delay, not cancellation, arrival delay or delay duration. Correlation and feature importance do not prove causation.')


def main():
    st.markdown('<style>.stApp {background-image:linear-gradient(90deg,rgba(6,20,33,.28),rgba(6,20,33,.07)),url("data:image/png;base64,' + hero_image() + '");}</style>', unsafe_allow_html=True)
    a, b = st.columns([1, 3], vertical_alignment='center')
    a.markdown('''<div class="brand"><svg viewBox="0 0 24 24" aria-label="FlightSense aircraft logo"><path d="M21 16v-2l-8-5V3.5a1.5 1.5 0 0 0-3 0V9l-8 5v2l8-2.5V19l-2 1.5V22l3.5-1 3.5 1v-1.5L13 19v-5.5z"/></svg>FlightSense</div><div class="brand-sub">AVIATION INTELLIGENCE</div>''', unsafe_allow_html=True)
    with b:
        page = st.radio('Main navigation', ['Home', 'Predict Flight', 'Flight Analytics', 'Model Performance', 'About'],
                        horizontal=True, label_visibility='collapsed', key='navigation')
    st.markdown('<div class="nav-rule"></div>', unsafe_allow_html=True)
    if not (DATA / 'processed.parquet').exists() or not (RESULTS / 'metrics.json').exists() or not (ROOT / 'models/flight_delay_model.joblib').exists():
        st.error('Project artifacts are missing. Run preprocessing.py, eda.py and train_model.py from the project folder.'); return
    if page == 'Home':
        home()
    else:
        with st.container(key='page_surface'):
            {'Predict Flight': prediction, 'Flight Analytics': analytics,
             'Model Performance': performance, 'About': about}[page]()
    st.markdown('''<footer class="footer">FlightSense · INT234 Predictive Analytics · Educational estimates from January 2024 flight records.<br>
    Custom 3D aviation artwork generated with OpenAI · Midnight blue, ivory and champagne design.</footer>''', unsafe_allow_html=True)


if __name__ == '__main__':
    main()
