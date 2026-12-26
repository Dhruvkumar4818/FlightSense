"""FlightSense: monochrome 3D aerospace telemetry dashboard and delay prediction."""
import base64
from datetime import date, time
import json
import math
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from preprocessing import ROOT, DATA, RESULTS
from predict import load_model, predict_flight

st.set_page_config(
    page_title='FlightSense | Aviation Intelligence',
    page_icon='assets/jet-3d.jpg',
    layout='wide',
)
st.markdown('<style>' + (ROOT / 'assets/style.css').read_text() + '</style>', unsafe_allow_html=True)

# Geographic reference coordinates (lat, lon) solely for plotting airport IATA codes
# present in the dataset (the BTS extract does not include coordinate columns).
AIRPORT_COORDS = {
    'ATL': (33.6407, -84.4277), 'DEN': (39.8561, -104.6737), 'DFW': (32.8998, -97.0403),
    'ORD': (41.9742, -87.9073), 'CLT': (35.2140, -80.9431), 'PHX': (33.4373, -112.0078),
    'LAX': (33.9416, -118.4085), 'LAS': (36.0840, -115.1537), 'MCO': (28.4312, -81.3081),
    'LGA': (40.7769, -73.8740), 'IAH': (29.9902, -95.3368), 'SEA': (47.4502, -122.3088),
    'DCA': (38.8512, -77.0402), 'EWR': (40.6895, -74.1745), 'MIA': (25.7959, -80.2870),
    'BOS': (42.3656, -71.0096), 'SFO': (37.6213, -122.3790), 'MSP': (44.8848, -93.2223),
    'SLC': (40.7899, -111.9791), 'DTW': (42.2162, -83.3554), 'JFK': (40.6413, -73.7781),
    'FLL': (26.0742, -80.1506), 'PHL': (39.8744, -75.2424), 'BWI': (39.1774, -76.6684),
    'BNA': (36.1263, -86.6774), 'SAN': (32.7338, -117.1933), 'TPA': (27.9755, -82.5332),
    'AUS': (30.1975, -97.6664), 'DAL': (32.8471, -96.8518), 'MDW': (41.7868, -87.7522),
    'IAD': (38.9531, -77.4565), 'HNL': (21.3187, -157.9225), 'OGG': (20.8986, -156.4305),
    'STL': (38.7487, -90.3700), 'PDX': (45.5898, -122.5951), 'HOU': (29.6454, -95.2789),
    'RDU': (35.8801, -78.7880), 'SMF': (38.6951, -121.5908), 'MSY': (29.9934, -90.2580),
    'SJC': (37.3639, -121.9289), 'MCI': (39.2976, -94.7139), 'RSW': (26.5362, -81.7552),
    'SNA': (33.6757, -117.8682), 'OAK': (37.7126, -122.2197), 'IND': (39.7173, -86.2944),
    'PIT': (40.4915, -80.2329), 'CVG': (39.0488, -84.6678), 'CLE': (41.4117, -81.8498),
    'CMH': (39.9980, -82.8919), 'SAT': (29.5337, -98.4698), 'ANC': (61.1743, -149.9982),
    'BDL': (41.9389, -72.6832), 'PBI': (26.6832, -80.0956), 'JAX': (30.4941, -81.6879),
    'SJU': (18.4394, -66.0018),
}

PLANE_SVG = '''<div class="plane-accent"><svg viewBox="0 0 64 40" aria-hidden="true">
  <g transform="translate(32 20) rotate(-18) translate(-32 -20)">
    <path d="M55 20c0-1.6-4.5-2.8-10.5-3.1L29 16.4 18 4.2h-4.5l6.5 12.2-9.5.4-4-5.2H4l2.2 8.4L4 28.4h2.5l4-5.2 9.5.4-6.5 12.2H18l11-12.2 15.5-.5C50.5 22.8 55 21.6 55 20z"
          fill="#f3f4f6" opacity="0.9"/>
  </g>
</svg></div>'''


@st.cache_data
def read_data():
    columns = ['flight_date', 'airline', 'origin', 'destination', 'hour', 'month', 'delayed', 'delay_minutes']
    d = pd.read_parquet(DATA / 'processed.parquet', columns=columns)
    for column in ['airline', 'origin', 'destination']:
        d[column] = d[column].astype('category')
    return d


@st.cache_resource
def saved_model():
    return load_model()


@st.cache_data
def report(name):
    return json.loads((RESULTS / name).read_text())


@st.cache_data
def read_summary(name):
    df = pd.read_csv(RESULTS / name)
    if 'flight_date' in df.columns:
        df['flight_date'] = pd.to_datetime(df['flight_date'])
    return df


@st.cache_data
def jet_hero_b64():
    return base64.b64encode((ROOT / 'assets/jet-3d.jpg').read_bytes()).decode()


@st.cache_data
def base_network_aggregates():
    """Aggregate full processed.parquet once with zero cache-key hashing on reruns."""
    d = read_data()
    airports = (
        d.groupby('origin', observed=True)
        .agg(flights=('delayed', 'size'), delay_rate=('delayed', 'mean'), avg_delay=('delay_minutes', 'mean'))
        .reset_index()
    )
    routes = (
        d.groupby(['origin', 'destination'], observed=True)
        .agg(flights=('delayed', 'size'), delay_rate=('delayed', 'mean'))
        .reset_index()
    )
    return airports, routes


@st.cache_data
def filtered_network_aggregates(airlines_key, airports_key, start_str, end_str):
    """Lightweight tuple-keyed cache so Analytics filters never hash 558K rows."""
    if not airlines_key and not airports_key and start_str == '' and end_str == '':
        return base_network_aggregates()
    d = read_data()
    if airlines_key:
        d = d[d['airline'].isin(airlines_key)]
    if airports_key:
        d = d[d['origin'].isin(airports_key)]
    if start_str and end_str:
        d = d[d['flight_date'].between(pd.Timestamp(start_str), pd.Timestamp(end_str))]
    airports = (
        d.groupby('origin', observed=True)
        .agg(flights=('delayed', 'size'), delay_rate=('delayed', 'mean'), avg_delay=('delay_minutes', 'mean'))
        .reset_index()
    )
    routes = (
        d.groupby(['origin', 'destination'], observed=True)
        .agg(flights=('delayed', 'size'), delay_rate=('delayed', 'mean'))
        .reset_index()
    )
    return airports, routes


def _curved_arc(lat1, lon1, lat2, lon2, n=10, arch=0.16):
    mid_lat = (lat1 + lat2) / 2.0
    mid_lon = (lon1 + lon2) / 2.0
    dx, dy = lon2 - lon1, lat2 - lat1
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return [lat1, lat2], [lon1, lon2]
    nx, ny = -dy / dist, dx / dist
    if ny < 0:
        nx, ny = -nx, -ny
    offset = min(dist * arch, 7.0)
    t = np.linspace(0.0, 1.0, n)
    lats = (1 - t) ** 2 * lat1 + 2 * (1 - t) * t * (mid_lat + ny * offset) + t ** 2 * lat2
    lons = (1 - t) ** 2 * lon1 + 2 * (1 - t) * t * (mid_lon + nx * offset) + t ** 2 * lon2
    return lats.tolist(), lons.tolist()


def _style_compact(fig, height=130, margin=None, hovermode='x unified'):
    fig.update_layout(
        template='plotly_dark',
        font=dict(family='Inter, Arial, sans-serif', color='#9ca3af', size=9.5),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=margin or dict(l=32, r=8, t=6, b=20),
        height=height,
        showlegend=False,
        hovermode=hovermode,
        hoverlabel=dict(bgcolor='#0b0d12', bordercolor='#38bdf8', font=dict(color='#ffffff', size=10.5)),
    )
    fig.update_xaxes(
        showgrid=False, zeroline=False, tickfont=dict(color='#71717a', size=9), linecolor='#27272a',
        showspikes=True, spikemode='across', spikesnap='cursor', spikecolor='rgba(56, 189, 248, 0.55)', spikethickness=1, spikedash='dot',
    )
    fig.update_yaxes(
        gridcolor='rgba(255, 255, 255, 0.08)', zeroline=False,
        tickfont=dict(color='#71717a', size=9), linecolor='rgba(0,0,0,0)', nticks=4,
    )
    return fig


def _info_popover_html(info):
    if not info:
        return ''
    what, chart_type, algo = info
    return (
        f'<div class="graph-info-pop" role="tooltip">'
        f'<div class="gi-row"><span class="gi-lbl">Shows:</span>{what}</div>'
        f'<div class="gi-row"><span class="gi-lbl">Type:</span>{chart_type}</div>'
        f'<div class="gi-row"><span class="gi-lbl">Algo:</span>{algo}</div>'
        f'</div>'
    )


def panel_header(title, badge=None, badge_amber=False, info=None):
    badge_cls = 'panel-badge amber' if badge_amber else 'panel-badge'
    badge_html = f'<span class="{badge_cls}">{badge}</span>' if badge else ''
    info_html = (
        f'<span class="info-wrap"><span class="info-hint" aria-label="Graph info">i</span>{_info_popover_html(info)}</span>'
        if info else ''
    )
    st.markdown(
        f'<div class="panel-head"><div class="panel-title">{title}{info_html}</div>{badge_html}</div>',
        unsafe_allow_html=True,
    )


def chart(fig, height=295, info=None, card_key=None):
    fig.update_layout(
        template='plotly_dark',
        font=dict(family='Inter, Arial, sans-serif', color='#a1a7b3', size=11),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=8, r=12, t=36, b=22),
        height=height,
        title_font=dict(size=12.5, color='#ffffff'),
        legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#a1a7b3', size=10)),
        hoverlabel=dict(bgcolor='#0b0c0e', bordercolor='#ffffff', font=dict(color='#ffffff', size=11)),
    )
    fig.update_xaxes(
        gridcolor='#1f2228', zerolinecolor='#2e323b', tickfont=dict(color='#8b919d', size=10), linecolor='#272a32',
        showspikes=True, spikemode='across', spikesnap='cursor', spikecolor='rgba(56, 189, 248, 0.5)', spikethickness=1, spikedash='dot',
    )
    fig.update_yaxes(gridcolor='#1f2228', zerolinecolor='#2e323b', tickfont=dict(color='#8b919d', size=10), linecolor='#272a32')
    if info and card_key:
        with st.container(key=card_key):
            st.markdown(
                f'<div style="display:flex;justify-content:flex-end;margin-bottom:-18px;position:relative;z-index:20;">'
                f'<span class="info-wrap align-right"><span class="info-hint" aria-label="Graph info">i</span>{_info_popover_html(info)}</span></div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})
    else:
        st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})


@st.cache_data
def home_charts():
    """Pre-build compact Home figures directly from EDA summary CSVs (fast, zero raw-row groupby)."""
    daily = read_summary('flight_date_summary.csv').sort_values('flight_date')
    daily['pct'] = daily['delay_rate'] * 100

    # 1. Daily delay rate area chart (Electric Cyan HUD accent)
    fig_delay = go.Figure(go.Scatter(
        x=daily['flight_date'], y=daily['pct'], mode='lines+markers',
        line=dict(color='#38bdf8', width=2.0),
        marker=dict(size=3.5, color='#e0f2fe', line=dict(color='#38bdf8', width=1)),
        fill='tozeroy', fillcolor='rgba(56, 189, 248, 0.16)',
        hovertemplate='<b>%{x|%b %d}</b>: %{y:.1f}%<extra></extra>',
    ))
    fig_delay.update_yaxes(ticksuffix='%', range=[0, float(daily['pct'].max()) * 1.15])
    fig_delay.update_xaxes(tickformat='%b %d', nticks=5)
    _style_compact(fig_delay, height=114)

    # 2. Daily flight volume bar chart (Titanium Gold gradient)
    fig_vol = go.Figure(go.Bar(
        x=daily['flight_date'], y=daily['flights'],
        marker=dict(color='rgba(245, 158, 11, 0.72)', line=dict(color='#fbbf24', width=0.5)),
        hovertemplate='<b>%{x|%b %d}</b>: %{y:,} flights<extra></extra>',
    ))
    fig_vol.update_layout(bargap=0.22)
    fig_vol.update_xaxes(tickformat='%b %d', nticks=5)
    fig_vol.update_yaxes(tickformat='~s', range=[0, float(daily['flights'].max()) * 1.18])
    _style_compact(fig_vol, height=94, margin=dict(l=34, r=8, t=8, b=20))

    # 3. Hourly delay spline wave (Emerald Mint curve)
    hourly = read_summary('hour_summary.csv').sort_values('hour')
    hourly = hourly[hourly['hour'] >= 5].copy()
    hourly['pct'] = hourly['delay_rate'] * 100
    fig_hour = go.Figure(go.Scatter(
        x=hourly['hour'], y=hourly['pct'], mode='lines',
        line=dict(color='#34d399', width=2.1, shape='spline', smoothing=1.2),
        fill='tozeroy', fillcolor='rgba(52, 211, 153, 0.16)',
        hovertemplate='<b>%{x:02d}:00</b>: %{y:.1f}%<extra></extra>',
    ))
    fig_hour.update_yaxes(ticksuffix='%', range=[0, float(hourly['pct'].max()) * 1.18])
    fig_hour.update_xaxes(tickvals=[6, 10, 14, 18, 22], ticktext=['06h', '10h', '14h', '18h', '22h'])
    _style_compact(fig_hour, height=144)

    # 4. Airline delay rate bar chart (Cobalt -> Cyan -> Champagne ramp)
    air = read_summary('airline_summary.csv').copy()
    air['pct'] = air['delay_rate'] * 100
    air = air.sort_values('pct', ascending=True)
    ramp = ['#334155', '#3b82f6', '#38bdf8', '#22d3ee', '#34d399', '#a3e635', '#facc15', '#fbbf24', '#f59e0b', '#fb7185']
    colors = [ramp[min(int(i * len(ramp) / max(len(air), 1)), len(ramp) - 1)] for i in range(len(air))]
    fig_air = go.Figure(go.Bar(
        x=air['airline'].astype(str), y=air['pct'],
        customdata=air['flights'],
        marker=dict(color=colors, line=dict(color='rgba(255,255,255,0.4)', width=0.5)),
        hovertemplate='<b>%{x}</b><br>Delay: %{y:.1f}%<br>Flights: %{customdata:,}<extra></extra>',
    ))
    fig_air.update_layout(bargap=0.28)
    fig_air.update_yaxes(ticksuffix='%', range=[0, float(air['pct'].max()) * 1.18])
    _style_compact(fig_air, height=118, margin=dict(l=32, r=6, t=2, b=20), hovermode='closest')

    return fig_delay, fig_vol, fig_hour, fig_air, len(air)


@st.cache_data
def build_donut_figure(delay_rate):
    on_time_pct = (1.0 - delay_rate) * 100
    delayed_pct = delay_rate * 100
    fig = go.Figure(go.Pie(
        values=[on_time_pct, delayed_pct],
        labels=['On-Time', 'Delayed'],
        hole=0.73,
        sort=False,
        direction='clockwise',
        textinfo='none',
        marker=dict(colors=['#38bdf8', '#fbbf24'], line=dict(color='#0e1014', width=2)),
        hovertemplate='<b>%{label}</b>: %{value:.1f}%<extra></extra>',
    ))
    fig.add_annotation(
        text=f'<b>{delay_rate:.1%}</b><br><span style="font-size:8px;color:#9ca3af;">DELAYED</span>',
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=13.5, color='#ffffff', family='Inter, Arial, sans-serif'),
    )
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=2, r=2, t=2, b=2), height=124, showlegend=False,
    )
    return fig


@st.cache_data
def build_network_figure(airlines_key=(), airports_key=(), start_str='', end_str='',
                         height=272, max_routes=90, highlight_route=None, globe_3d=True):
    """3D Orthographic Globe (interactive drag-to-rotate) or 2D route network."""
    airports_df, routes_df = filtered_network_aggregates(airlines_key, airports_key, start_str, end_str)
    airports_df = airports_df[airports_df['origin'].astype(str).isin(AIRPORT_COORDS)].copy()
    routes_df = routes_df[
        routes_df['origin'].astype(str).isin(AIRPORT_COORDS)
        & routes_df['destination'].astype(str).isin(AIRPORT_COORDS)
    ].copy()

    if not routes_df.empty:
        routes_df['pair'] = routes_df.apply(
            lambda r: tuple(sorted((str(r['origin']), str(r['destination'])))), axis=1
        )
        corridors = (
            routes_df.groupby('pair', observed=True)
            .agg(flights=('flights', 'sum'), delay_rate=('delay_rate', 'mean'))
            .reset_index()
            .nlargest(max_routes, 'flights')
        )
    else:
        corridors = pd.DataFrame(columns=['pair', 'flights', 'delay_rate'])

    fig = go.Figure()

    # Subtle silver constellation mesh among busiest hubs.
    hub_codes = airports_df.nlargest(30, 'flights')['origin'].astype(str).tolist()
    mesh_lats, mesh_lons, seen_mesh = [], [], set()
    for a in hub_codes:
        lat_a, lon_a = AIRPORT_COORDS[a]
        nearest = sorted(
            (math.hypot(lat_a - AIRPORT_COORDS[b][0], lon_a - AIRPORT_COORDS[b][1]), b)
            for b in hub_codes if b != a
        )[:3]
        for _, b in nearest:
            key = tuple(sorted((a, b)))
            if key in seen_mesh:
                continue
            seen_mesh.add(key)
            lat_b, lon_b = AIRPORT_COORDS[b]
            mesh_lats.extend([lat_a, lat_b, None])
            mesh_lons.extend([lon_a, lon_b, None])
    if mesh_lats:
        fig.add_trace(go.Scattergeo(
            lat=mesh_lats, lon=mesh_lons, mode='lines',
            line=dict(color='rgba(56, 189, 248, 0.22)', width=0.75),
            hoverinfo='skip', showlegend=False,
        ))

    # Multi-tone Electric Cyan + Champagne Gold curved flight arcs.
    arc_lats, arc_lons, hi_lats, hi_lons = [], [], [], []
    for idx, row in enumerate(corridors.itertuples(index=False)):
        o, dest = row.pair
        lats, lons = _curved_arc(*AIRPORT_COORDS[o], *AIRPORT_COORDS[dest], n=10, arch=0.16)
        if idx < 22:
            hi_lats.extend(lats + [None])
            hi_lons.extend(lons + [None])
        else:
            arc_lats.extend(lats + [None])
            arc_lons.extend(lons + [None])
    if arc_lats:
        fig.add_trace(go.Scattergeo(
            lat=arc_lats, lon=arc_lons, mode='lines',
            line=dict(color='rgba(56, 189, 248, 0.36)', width=0.9),
            hoverinfo='skip', showlegend=False,
        ))
    if hi_lats:
        fig.add_trace(go.Scattergeo(
            lat=hi_lats, lon=hi_lons, mode='lines',
            line=dict(color='rgba(251, 191, 36, 0.82)', width=1.35),
            hoverinfo='skip', showlegend=False,
        ))

    # Optional highlighted route for Predict Flight.
    if highlight_route:
        ho, hd = highlight_route
        if ho in AIRPORT_COORDS and hd in AIRPORT_COORDS:
            lats, lons = _curved_arc(*AIRPORT_COORDS[ho], *AIRPORT_COORDS[hd], n=18, arch=0.22)
            fig.add_trace(go.Scattergeo(
                lat=lats, lon=lons, mode='lines',
                line=dict(color='#fbbf24', width=2.8),
                hovertemplate=f'<b>{ho} → {hd}</b><extra></extra>',
                showlegend=False,
            ))
            fig.add_trace(go.Scattergeo(
                lat=[AIRPORT_COORDS[ho][0], AIRPORT_COORDS[hd][0]],
                lon=[AIRPORT_COORDS[ho][1], AIRPORT_COORDS[hd][1]],
                mode='markers+text', text=[ho, hd], textposition='top center',
                textfont=dict(color='#fef08a', size=11, family='Inter, Arial, sans-serif'),
                marker=dict(size=9, color='#fbbf24', line=dict(color='#ffffff', width=1.4)),
                hoverinfo='text', showlegend=False,
            ))

    # Concentric 3-layer glowing airport beacons (cyan bloom + gold halo + bright core).
    if not airports_df.empty:
        airports_df['lat'] = airports_df['origin'].astype(str).map(lambda c: AIRPORT_COORDS[c][0])
        airports_df['lon'] = airports_df['origin'].astype(str).map(lambda c: AIRPORT_COORDS[c][1])
        max_f = max(float(airports_df['flights'].max()), 1.0)
        scale = np.sqrt(airports_df['flights'].values / max_f)
        hover_text = [
            f'<b>{r.origin}</b><br>Flights: {r.flights:,}<br>Delay rate: {r.delay_rate:.1%}<br>Avg delay: {r.avg_delay:.1f} min'
            for r in airports_df.itertuples(index=False)
        ]
        fig.add_trace(go.Scattergeo(
            lat=airports_df['lat'], lon=airports_df['lon'], mode='markers',
            marker=dict(size=10 + scale * 20, color='rgba(56, 189, 248, 0.14)', line=dict(width=0)),
            hoverinfo='skip', showlegend=False,
        ))
        fig.add_trace(go.Scattergeo(
            lat=airports_df['lat'], lon=airports_df['lon'], mode='markers',
            marker=dict(size=5.5 + scale * 10, color='rgba(251, 191, 36, 0.34)', line=dict(width=0)),
            hoverinfo='skip', showlegend=False,
        ))
        fig.add_trace(go.Scattergeo(
            lat=airports_df['lat'], lon=airports_df['lon'], mode='markers',
            marker=dict(size=3.6 + scale * 5.8, color='#ffffff', line=dict(color='#38bdf8', width=0.9)),
            text=hover_text, hovertemplate='%{text}<extra></extra>', showlegend=False,
        ))

    if globe_3d:
        center_lon, center_lat, proj_scale = -96.0, 38.0, 2.05
        if highlight_route:
            pts = [AIRPORT_COORDS[c] for c in highlight_route if c in AIRPORT_COORDS]
            if pts:
                center_lat = float(np.mean([p[0] for p in pts]))
                center_lon = float(np.mean([p[1] for p in pts]))
                if any(lon < -128 or lon > -65 or lat < 23 or lat > 51 for lat, lon in pts):
                    proj_scale = 1.25
        fig.update_geos(
            projection_type='orthographic',
            projection_rotation=dict(lon=center_lon, lat=center_lat, roll=0),
            projection_scale=proj_scale,
            showland=True, landcolor='#141923',
            showocean=True, oceancolor='#07090e',
            showlakes=True, lakecolor='#07090e',
            showcountries=True, countrycolor='#2d3b52', countrywidth=0.8,
            showsubunits=True, subunitcolor='#222d3f', subunitwidth=0.65,
            showcoastlines=True, coastlinecolor='#38bdf8', coastlinewidth=0.7,
            bgcolor='rgba(0,0,0,0)', showframe=False,
        )
    else:
        lon_range, lat_range = [-127.5, -65.5], [23.5, 50.5]
        if highlight_route:
            pts = [AIRPORT_COORDS[c] for c in highlight_route if c in AIRPORT_COORDS]
            if any(lon < -127.5 or lon > -65.5 or lat < 23.5 or lat > 50.5 for lat, lon in pts):
                lon_range, lat_range = [-161.0, -63.0], [17.5, 62.5]
        fig.update_geos(
            scope='north america', projection_type='natural earth',
            lonaxis_range=lon_range, lataxis_range=lat_range,
            showland=True, landcolor='#16181e',
            showocean=True, oceancolor='rgba(11, 12, 14, 0.0)',
            showlakes=True, lakecolor='#0b0c0e',
            showcountries=True, countrycolor='#3f4451', countrywidth=0.75,
            showsubunits=True, subunitcolor='#2a2e38', subunitwidth=0.65,
            showcoastlines=True, coastlinecolor='#525866', coastlinewidth=0.85,
            bgcolor='rgba(0,0,0,0)', showframe=False,
        )

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=0, r=0, t=0, b=0), height=height,
        hoverlabel=dict(bgcolor='#0b0c0e', bordercolor='#ffffff', font=dict(color='#ffffff', size=11)),
    )
    return fig, len(corridors)


def heading(kicker, title, description):
    st.markdown(f'<div class="section-label">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="intro">{description}</p>', unsafe_allow_html=True)


def go_predict():
    st.session_state['navigation'] = 'Predict Flight'


def go_analytics():
    st.session_state['navigation'] = 'Flight Analytics'


def stats(d):
    cols = st.columns(4)
    cols[0].metric('Flights analyzed', f'{len(d):,}')
    cols[1].metric('Departure delay rate', f'{d.delayed.mean():.1%}')
    cols[2].metric('Average departure delay', f'{d.delay_minutes.mean():.1f} min')
    cols[3].metric('Departure airports', f'{d.origin.nunique():,}')


def importance_chart(page_tag='main'):
    a = read_summary('feature_importance.csv').sort_values('importance').tail(10)
    fig = px.bar(
        a, x='importance', y='feature', orientation='h', error_x='std',
        title='Model Feature Drivers',
        color_discrete_sequence=['#fbbf24'],
        labels={'importance': 'Decrease in validation ROC-AUC', 'feature': ''},
    )
    fig.update_traces(marker=dict(line=dict(color='#ffffff', width=0.5)))
    chart(
        fig,
        card_key=f'gcard_importance_{page_tag}',
        info=(
            'Top 10 predictors ranked by validation ROC-AUC drop when shuffled (± std).',
            'Horizontal Bar Chart with Error Bars',
            'sklearn permutation_importance (n_repeats=3, roc_auc) on Random Forest.',
        ),
    )
    st.caption('Permutation importance on validation data. Correlated features can share importance. These associations do not establish causes.')


def home():
    quality = report('data_quality.json')
    metrics = report('metrics.json')
    origins = read_summary('origin_summary.csv')
    fig_delay, fig_vol, fig_hour, fig_air, carrier_count = home_charts()
    fig_map, corridor_count = build_network_figure(height=272, max_routes=90, globe_3d=True)

    total_flights = int(quality['clean_rows'])
    delay_rate = float(quality['delay_rate'])
    on_time_rate = 1.0 - delay_rate
    delayed_count = int(quality['class_counts']['1'])
    on_time_count = int(quality['class_counts']['0'])
    avg_delay = float(quality['average_delay_minutes'])
    airport_count = int(len(origins))
    period_label = pd.Timestamp(quality['start_date']).strftime('%b %Y')
    date_span = f"{quality['start_date']} to {quality['end_date']}"
    recall_pct = int(round(metrics['test']['recall'] * 100))
    on_time_pct = int(round(on_time_rate * 100))
    test_auc = float(metrics['test']['roc_auc'])
    selected_model = metrics['selected_model']
    decision_threshold = float(metrics['threshold'])

    # 3D Obsidian & Silver Jet Hero Stage (matching reference aesthetic)
    st.markdown(
        f'''<section class="jet-hero-stage">
        <img class="jet-hero-img" src="data:image/jpeg;base64,{jet_hero_b64()}" alt="FlightSense 3D Obsidian Jet" />
        <div class="jet-hero-scrim"></div>
        <div class="jet-hero-crosshair"></div>
        <div class="jet-rail">
          <span class="jet-rail-num">01</span>
          <span class="jet-rail-line"></span>
          <span class="jet-rail-dot"></span>
        </div>
        <div class="jet-hero-content">
          <div class="jet-eyebrow">Predictive Aviation Intelligence · {period_label}</div>
          <h1 class="jet-title">Unlocking delay signals<br>before departure</h1>
          <p class="jet-sub">Analyzing {total_flights:,} US domestic flights across {airport_count:,} airports with {selected_model} classification and interactive 3D route telemetry.</p>
          <div class="jet-pills">
            <span class="jet-pill"><strong>{total_flights:,}</strong> flights</span>
            <span class="jet-pill"><strong>{airport_count:,}</strong> airports</span>
            <span class="jet-pill">Avg delay <strong>{avg_delay:.1f} min</strong></span>
            <span class="jet-pill">Threshold <strong>{decision_threshold:.2f}</strong></span>
          </div>
        </div>
        </section>''',
        unsafe_allow_html=True,
    )

    with st.container(key='hero_cta_row'):
        cta1, cta2, _ = st.columns([1.1, 1.1, 2.8], gap='small')
        cta1.button('Predict delay risk →', type='primary', on_click=go_predict, width='stretch')
        cta2.button('Explore analytics →', type='secondary', on_click=go_analytics, width='stretch')

    # Main asymmetric telemetry grid
    col_left, col_right = st.columns([1.06, 2.14], gap='small')

    with col_left:
        with st.container(key='card_delay_trend'):
            with st.container(key='gcard_delay'):
                panel_header(
                    'Daily Delay Rate', badge=period_label, badge_amber=True,
                    info=(
                        'Share (%) of completed flights departing 15+ min late per day.',
                        'Area Line Chart',
                        'Daily groupby(flight_date).delayed.mean() aggregation (eda.py).',
                    ),
                )
                st.plotly_chart(fig_delay, width='stretch', config={'displayModeBar': False})
            st.markdown('<div class="panel-divider"></div>', unsafe_allow_html=True)
            with st.container(key='gcard_volume'):
                panel_header(
                    'Daily Flight Volume', badge='Flights / Day',
                    info=(
                        'Total completed domestic flights operated per calendar day.',
                        'Vertical Bar Histogram',
                        'Daily groupby(flight_date).delayed.size() count aggregation (eda.py).',
                    ),
                )
                st.plotly_chart(fig_vol, width='stretch', config={'displayModeBar': False})

        with st.container(key='card_hourly'):
            panel_header(
                'Hourly Delay Curve', badge='Local Time',
                info=(
                    'Departure delay rate (%) by scheduled local departure hour (05:00–23:00).',
                    'Spline Area Chart',
                    'Hourly groupby(hour).delayed.mean() from CRSDepTime (eda.py).',
                ),
            )
            st.plotly_chart(fig_hour, width='stretch', config={'displayModeBar': False})

    with col_right:
        top_mid, top_far = st.columns([1.15, 1.0], gap='small')
        with top_mid:
            with st.container(key='card_airlines'):
                panel_header(
                    'Airline Delay Rate', badge=f'{carrier_count} Carriers',
                    info=(
                        f'Departure delay rate (%) across {carrier_count} marketing carriers.',
                        'Vertical Bar Chart',
                        'Carrier groupby(airline).delayed.mean() sorted ascending (eda.py).',
                    ),
                )
                st.markdown(PLANE_SVG, unsafe_allow_html=True)
                st.plotly_chart(fig_air, width='stretch', config={'displayModeBar': False})

        with top_far:
            with st.container(key='card_kpi_ring'):
                panel_header(
                    'Model & Network Status', badge=selected_model,
                    info=(
                        'On-time vs. delayed (15+ min) split paired with test Recall & ROC-AUC.',
                        'Donut Ring Chart & KPI Cards',
                        f'{selected_model} binary classifier evaluated on untouched test split (train_model.py).',
                    ),
                )
                c_boxes, c_ring = st.columns([1.06, 0.96], vertical_alignment='center')
                with c_boxes:
                    st.markdown(
                        f'<div class="kpi-box-row">'
                        f'<div class="kpi-box"><div class="kpi-box-val">{on_time_pct}<span>%</span></div><div class="kpi-box-lbl">On-Time</div></div>'
                        f'<div class="kpi-box"><div class="kpi-box-val amber">{recall_pct}<span>%</span></div><div class="kpi-box-lbl">Test Recall</div></div>'
                        f'</div>'
                        f'<div class="kpi-legend">'
                        f'<div class="kpi-legend-item"><span class="kpi-legend-left"><span class="swatch blue"></span>On-Time</span><span>{on_time_count:,}</span></div>'
                        f'<div class="kpi-legend-item"><span class="kpi-legend-left"><span class="swatch amber"></span>Delayed</span><span>{delayed_count:,}</span></div>'
                        f'<div class="kpi-legend-item"><span class="kpi-legend-left"><span class="swatch slate"></span>Test ROC-AUC</span><span>{test_auc:.3f}</span></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                with c_ring:
                    st.plotly_chart(build_donut_figure(delay_rate), width='stretch', config={'displayModeBar': False})

        with st.container(key='card_network_map'):
            panel_header(
                '3D US Route Globe', badge=f'Top {corridor_count} Corridors', badge_amber=True,
                info=(
                    f'Interactive 3D orthographic globe of airport hubs and top {corridor_count} corridors (drag to rotate).',
                    '3D Orthographic Geo Network Globe',
                    'Corridor volume ranking + quadratic Bezier arc & k-nearest-hub mesh.',
                ),
            )
            st.plotly_chart(fig_map, width='stretch', config={'displayModeBar': False})

    # Compact 3-step cards populated from real artifact metadata.
    cols = st.columns(3, gap='small')
    for col, number, title, text in zip(
        cols,
        ['01', '02', '03'],
        ['Choose your flight', 'Read the delay signal', 'Explore the 3D network'],
        [
            'Select carrier, origin, destination, local schedule, and distance.',
            f'{selected_model} combines cyclic time features with lagged training history.',
            f'Filter {carrier_count} carriers and {airport_count:,} airports across {total_flights:,} records.',
        ],
    ):
        col.markdown(
            f'<section class="step"><span>{number}</span><h3>{title}</h3><p>{text}</p></section>',
            unsafe_allow_html=True,
        )
    st.markdown(
        f'<div class="step-row-caption">Historical dataset coverage: {date_span} · Educational estimates only; no live weather or flight status feed is connected.</div>',
        unsafe_allow_html=True,
    )


def prediction():
    metrics = report('metrics.json')
    test_start = metrics['splits']['test']['start']
    test_end = metrics['splits']['test']['end']
    heading(
        'DEPARTURE INTELLIGENCE',
        'Predict your flight',
        'Enter scheduled flight details to estimate the probability of departing at least 15 minutes late.',
    )
    b = saved_model()
    st.caption(f'For a prediction within the evaluated test period, choose {test_start} to {test_end}. Other dates are allowed with a coverage notice.')
    with st.form('flight_form'):
        st.subheader('Flight details')
        a, c, e = st.columns(3)
        airlines = b['options']['airline']
        origins = b['options']['origin']
        destinations = b['options']['destination']
        airline = a.selectbox('Airline (marketing carrier)', airlines, index=airlines.index('UA') if 'UA' in airlines else 0)
        origin = c.selectbox('Departure airport', origins, index=origins.index('EWR') if 'EWR' in origins else 0)
        destination = e.selectbox('Destination airport', destinations, index=destinations.index('ORD') if 'ORD' in destinations else 0)
        a, c, e = st.columns(3)
        default_date = pd.Timestamp(test_start).date()
        flight_date = a.date_input('Flight date', value=default_date, min_value=date(2024, 1, 1), max_value=date(2030, 12, 31))
        departure = c.time_input('Scheduled departure (local time)', value=time(14, 30))
        distance = e.number_input('Flight distance (miles)', min_value=1.0, max_value=12000.0, value=719.0, step=1.0)
        st.caption('Use the scheduled local departure time and route distance, not the actual departure time. Airline and airport codes come from the training data.')
        submitted = st.form_submit_button('Estimate delay risk →', type='primary', width='stretch')
    if submitted:
        try:
            r = predict_flight(airline, origin, destination, flight_date, departure.strftime('%H:%M'), distance, b)
            st.session_state['last_prediction'] = {
                'result': r,
                'route': f'{origin} → {destination}',
                'date': str(flight_date),
                'time': departure.strftime('%H:%M'),
                'airline': airline,
                'distance': distance,
            }
        except ValueError as exc:
            st.session_state.pop('last_prediction', None)
            st.error(str(exc))
    if 'last_prediction' not in st.session_state:
        return
    entry = st.session_state['last_prediction']
    r = entry['result']
    st.caption(f"Last submitted flight: {entry['airline']} · {entry['route']} · {entry['date']} at {entry['time']}")

    res_col, map_col = st.columns([1.22, 1.0], gap='medium')
    with res_col:
        st.markdown(
            f'''<section class="result {r['risk'].lower()}"><div class="eyebrow" style="color:inherit">{r['risk']} delay risk</div>
            <h3>{r['status']}</h3><div class="probability">{r['probability']:.1%}</div><p>Estimated probability of a departure delay of 15+ minutes</p></section>''',
            unsafe_allow_html=True,
        )
        a, c, e = st.columns(3)
        a.metric('Airline history', f"{r['airline_historical_delay_rate']:.1%}")
        c.metric('Origin history', f"{r['origin_historical_delay_rate']:.1%}")
        e.metric('Prior flights', f"{r['origin_historical_flights']:,}")
    with map_col:
        o_code, d_code = entry['route'].split(' → ')
        if o_code in AIRPORT_COORDS and d_code in AIRPORT_COORDS:
            with st.container(key='gcard_predict_route'):
                panel_header(
                    f'3D Route · {o_code} → {d_code}', badge=f"{entry['distance']:,.0f} mi", badge_amber=True,
                    info=(
                        f'Predicted corridor {o_code} → {d_code} on 3D orthographic globe.',
                        '3D Orthographic Geo Route Overlay',
                        'Quadratic Bezier great-circle arc + lagged airport delay history lookup.',
                    ),
                )
                fig_route, _ = build_network_figure(height=255, max_routes=25, highlight_route=(o_code, d_code), globe_3d=True)
                st.plotly_chart(fig_route, width='stretch', config={'displayModeBar': False})
        else:
            st.info('Route coordinates unavailable for map overlay; prediction remains unaffected.')

    st.caption(f"History through {r['history_cutoff']} (smoothed, training records only). Model: {r['model']}. Classification threshold: {r['threshold']:.1%}.")
    st.caption('Risk bands: low below 30%, moderate 30–60%, high 60% or above. The classification threshold is tuned separately for F1, so a moderate risk can still produce “Delay likely”. Probabilities are not calibrated.')
    for warning in r['warnings']:
        st.warning(warning)
    route = b['route_distances']
    route = route[(route.origin == entry['route'].split(' → ')[0]) & (route.destination == entry['route'].split(' → ')[1])]
    if route.empty:
        st.warning('This route was not present in training. The estimate extrapolates from individual airline and airport patterns.')
    else:
        st.caption(f"Training-data median distance for this route: {route.distance.iloc[0]:,.0f} miles. Submitted distance: {entry['distance']:,.0f} miles.")
    st.download_button('Download prediction (JSON)', json.dumps(entry, indent=2), 'flightsense_prediction.json', 'application/json')


def analytics():
    quality = report('data_quality.json')
    min_date = pd.Timestamp(quality['start_date']).date()
    max_date = pd.Timestamp(quality['end_date']).date()
    heading(
        'THE AVIATION PICTURE',
        'Flight analytics',
        f"Explore completed flights from {quality['start_date']} to {quality['end_date']}. Filters update the telemetry charts and 3D network globe below.",
    )
    d = read_data()
    with st.expander('Filter flight records', expanded=True):
        a, b, c = st.columns([1, 1, 1.4])
        airlines = a.multiselect('Airlines', sorted(d.airline.unique()))
        airports = b.multiselect('Departure airports', sorted(d.origin.unique()))
        period = c.date_input('Date range', value=(min_date, max_date), min_value=min_date, max_value=max_date)
    if airlines:
        d = d[d.airline.isin(airlines)]
    if airports:
        d = d[d.origin.isin(airports)]
    if len(period) != 2:
        st.info('Choose both a start and end date.')
        return
    d = d[d.flight_date.between(pd.Timestamp(period[0]), pd.Timestamp(period[1]))]
    if d.empty:
        st.info('No flights match these filters.')
        return
    stats(d)

    is_full = (not airlines and not airports and period[0] == min_date and period[1] == max_date)
    fig_map, corridor_count = build_network_figure(
        airlines_key=() if is_full else tuple(sorted(airlines)),
        airports_key=() if is_full else tuple(sorted(airports)),
        start_str='' if is_full else str(period[0]),
        end_str='' if is_full else str(period[1]),
        height=285,
        max_routes=75,
        globe_3d=True,
    )
    with st.container(key='gcard_analytics_map'):
        panel_header(
            '3D Filtered Route Globe', badge=f'{corridor_count} Corridors', badge_amber=True,
            info=(
                f'Top {corridor_count} flight corridors & airport stats on 3D globe (drag to rotate).',
                '3D Orthographic Geo Network Globe',
                'Filtered groupby(origin, destination) aggregation + Bezier arc interpolation.',
            ),
        )
        st.plotly_chart(fig_map, width='stretch', config={'displayModeBar': False})

    left, right = st.columns(2)
    for key, title, color, column, info in [
        (
            'airline', 'Airline departure delay rate', '#fbbf24', left,
            (
                'Share (%) of delayed flights across selected marketing carriers.',
                'Horizontal Bar Chart',
                'Filtered groupby(airline).delayed.agg([mean, size]) sorted by rate.',
            ),
        ),
        (
            'origin', 'Busiest departure airports', '#38bdf8', right,
            (
                'Delay rate (%) for the top 12 departure airports by flight count.',
                'Horizontal Bar Chart',
                'Filtered groupby(origin).delayed.agg([mean, size]) with nlargest(12, size).',
            ),
        ),
    ]:
        a = d.groupby(key, observed=True).delayed.agg(['mean', 'size']).reset_index().nlargest(12, 'size').sort_values('mean')
        a['delay_percent'] = a['mean'] * 100
        with column:
            chart(
                px.bar(
                    a, x='delay_percent', y=key, orientation='h', title=title,
                    hover_data=['size'], color_discrete_sequence=[color],
                    labels={'delay_percent': 'Delayed (%)', key: '', 'size': 'Flights'},
                ),
                card_key=f'gcard_analytics_{key}',
                info=info,
            )

    left, right = st.columns(2)
    for key, title, color, fill_rgba, column, info in [
        (
            'hour', 'Delay patterns by scheduled hour', '#34d399', 'rgba(52, 211, 153, 0.16)', left,
            (
                'Departure delay rate (%) by scheduled local hour (00:00–23:00).',
                'Spline Area Line Chart',
                'Filtered groupby(hour).delayed.mean() from CRSDepTime.',
            ),
        ),
        (
            'flight_date', 'Daily departure delay trend', '#38bdf8', 'rgba(56, 189, 248, 0.16)', right,
            (
                'Day-by-day departure delay rate (%) within the selected date range.',
                'Area Line Chart',
                'Filtered groupby(flight_date).delayed.mean() time-series aggregation.',
            ),
        ),
    ]:
        a = d.groupby(key, observed=True).delayed.mean().reset_index()
        a['delay_percent'] = a.delayed * 100
        fig = go.Figure(go.Scatter(
            x=a[key], y=a['delay_percent'], mode='lines+markers',
            line=dict(color=color, width=2, shape='spline' if key == 'hour' else 'linear'),
            marker=dict(size=4, color=color),
            fill='tozeroy', fillcolor=fill_rgba,
            hovertemplate='%{x}: %{y:.1f}%<extra></extra>',
        ))
        fig.update_layout(
            title=title,
            xaxis_title='Local departure hour' if key == 'hour' else 'Flight date',
            yaxis_title='Delayed (%)',
        )
        with column:
            chart(fig, card_key=f'gcard_analytics_{key}', info=info)

    left, right = st.columns(2)
    with left:
        a = d.groupby('month').delayed.agg(['mean', 'size']).reset_index()
        a['delay_percent'] = a['mean'] * 100
        a['month_label'] = a['month'].apply(lambda m: f'{pd.Timestamp(year=min_date.year, month=int(m), day=1):%B %Y}')
        chart(
            px.bar(
                a, x='month_label', y='delay_percent', title='Monthly coverage',
                labels={'month_label': '', 'delay_percent': 'Delayed (%)'},
                color_discrete_sequence=['#38bdf8'],
            ),
            card_key='gcard_analytics_month',
            info=(
                'Aggregate departure delay rate (%) for the month(s) in the extract.',
                'Vertical Bar Chart',
                'Descriptive groupby(month).delayed.mean() aggregation.',
            ),
        )
        st.caption(f"Only {len(a)} month(s) present in the extract. This chart cannot establish a seasonal pattern.")
    with right:
        importance_chart('analytics')

    busiest = d.groupby('flight_date').delayed.mean().idxmax()
    st.info(f"Within the current filters, {busiest:%d %B} had the highest delay share ({d.loc[d.flight_date.eq(busiest), 'delayed'].mean():.1%}). Airport comparisons show the busiest airports by flight count; small samples can be unstable.")
    st.caption('Average delay includes early departures as negative minutes. Cancelled and diverted flights are excluded. The model-importance chart is fixed validation evidence and does not change with dashboard filters.')


def performance():
    heading(
        'MEASURED, NOT ASSUMED',
        'Model performance',
        'Validation selects the model. A later, untouched period measures how well it generalizes.',
    )
    r = report('metrics.json')
    st.subheader(r['selected_model'])
    st.write(r['selection_reason'])
    st.caption(f"Training sample: {r['training_sample_rows']:,} flights. History uses all eligible training records. Decision threshold: {r['threshold']:.1%}.")
    st.subheader('Chronological evaluation')
    st.dataframe(pd.DataFrame(r['splits']).T, width='stretch')
    st.subheader('Validation comparison and tuning')
    compare = read_summary('validation_comparison.csv')
    st.dataframe(
        compare.style.format({key: '{:.3f}' for key in ['threshold', 'accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'brier_score']}),
        hide_index=True,
        width='stretch',
    )
    st.caption('Every row is a fitted candidate. Parameter settings and decision thresholds were compared using validation F1. The baseline retains its 0.50 threshold.')
    st.subheader('Final test results')
    columns = st.columns(5)
    for column, key in zip(columns, ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']):
        column.metric(key.replace('_', ' ').upper(), f"{r['test'][key]:.3f}")
    st.caption(f"Majority baseline on test: accuracy {r['test_baseline']['accuracy']:.3f}, F1 {r['test_baseline']['f1']:.3f}. Raw-probability Brier score: {r['test']['brier_score']:.3f} (lower is better).")
    left, right = st.columns(2)
    with left:
        matrix = r['test']['confusion_matrix']
        chart(
            px.imshow(
                matrix, x=['On time', 'Delayed'], y=['On time', 'Delayed'], text_auto=True,
                color_continuous_scale=[[0.0, '#111317'], [0.45, '#0284c7'], [1.0, '#fbbf24']],
                title='Test confusion matrix',
                labels={'x': 'Predicted status', 'y': 'Actual status', 'color': 'Flights'},
            ),
            card_key='gcard_perf_cm',
            info=(
                'True vs. predicted On-Time and Delayed counts on untouched test flights.',
                'Annotated 2×2 Confusion Matrix Heatmap',
                f"sklearn confusion_matrix on {r['selected_model']} at F1 threshold {r['threshold']:.2f}.",
            ),
        )
    with right:
        a = read_summary('roc_curve.csv')
        fig = go.Figure(go.Scatter(
            x=a.false_positive_rate, y=a.true_positive_rate, mode='lines',
            name=f"Model AUC {r['test']['roc_auc']:.3f}",
            line=dict(color='#38bdf8', width=2.4),
            fill='tozeroy', fillcolor='rgba(56, 189, 248, 0.14)',
        ))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode='lines', name='Chance',
            line=dict(color='#52525b', dash='dash', width=1.4),
        ))
        fig.update_layout(title='Test ROC curve', xaxis_title='False positive rate', yaxis_title='True positive rate')
        chart(
            fig,
            card_key='gcard_perf_roc',
            info=(
                f"True Positive vs. False Positive rate across thresholds (AUC {r['test']['roc_auc']:.3f}).",
                'ROC Curve with Area Fill',
                f"sklearn roc_curve & roc_auc_score on {r['selected_model']} test probabilities.",
            ),
        )
    importance_chart('perf')
    st.info('Single-month data and a short holdout limit generalization. Weather, congestion and real-time aircraft rotation are unavailable. F1 tuning can increase false alarms and reduce accuracy relative to a majority baseline. Review all metrics together.')
    st.download_button('Download evaluation report', json.dumps(r, indent=2), 'flightsense_metrics.json', 'application/json')


def about():
    q = report('data_quality.json')
    heading(
        'PROJECT 19 · INT234',
        'About FlightSense',
        'A practical undergraduate project in predictive analytics, Python and aviation data exploration.',
    )
    st.subheader('The problem')
    st.write('Flight delays affect passenger connections, airport planning and airline operations. FlightSense treats departure delay as a binary classification problem: delayed means 15 minutes or more after scheduled departure. It offers historical risk estimates and descriptive comparisons for planning and learning.')
    st.subheader('The supplied data')
    st.write(f"The supplied archive contains {q['raw_rows']:,} records with {q['raw_columns']} original columns. After excluding cancellations, diversions and unavailable outcomes, {q['clean_rows']:,} completed flights remain ({q['start_date']} to {q['end_date']}).")
    st.write('The internal data dictionary attributes the extract to the US DOT Bureau of Transportation Statistics TranStats Marketing Carrier On-Time Performance table. The original download URL and redistributor license were not provided. This is not a live flight-tracking service.')
    st.subheader('How the model works')
    st.write('Inputs are marketing airline, origin, destination, scheduled local departure time, date and distance. Time is encoded cyclically; weekday, weekend and day-of-month features describe schedule patterns. Airline and airport histories use smoothed cumulative delay rates with a two-day lag, calculated from training records only.')
    st.write('Missing predictor values are imputed within a scikit-learn pipeline. Categorical values are one-hot encoded, rare airports are grouped, and numeric features are standardized. Actual departure time, actual delay, delay causes and other post-flight measurements never enter the model.')
    st.subheader('Syllabus alignment')
    st.table(pd.DataFrame([
        ['Unit I', 'Data understanding, cleaning, distributions, relationships and encoding'],
        ['Unit II', 'Naive Bayes and Decision Tree classification'],
        ['Unit VI', 'Random Forest, parameter tuning and model evaluation'],
    ], columns=['Syllabus unit', 'Implementation']))
    st.caption('The syllabus describes R in preprocessing; this implementation uses Python as requested. Regression, clustering, neural networks and SVM are omitted because they add unnecessary scope to this classification task.')
    st.subheader('Boundaries and interpretation')
    st.write('Probabilities are raw model estimates and have not been calibrated. Predictions for later dates reuse frozen training history and should be treated as educational extrapolation. The model predicts departure delay, not cancellation, arrival delay or delay duration. Correlation and feature importance do not prove causation.')


def main():
    q = report('data_quality.json')
    period_label = pd.Timestamp(q['start_date']).strftime('%b %Y')
    a, b = st.columns([1.05, 2.45], vertical_alignment='center')
    a.markdown(
        f'''<div class="brand-wrap">
        <div class="brand"><svg viewBox="0 0 24 24" aria-label="FlightSense winged logo"><path d="M12 20c-1.1-4.8-4.5-9.1-10-13 3.7 1.3 6.8 3.5 9.2 6.8L12 4l.8 9.8c2.4-3.3 5.5-5.5 9.2-6.8-5.5 3.9-8.9 8.2-10 13z"/></svg>FlightSense</div>
        <span class="brand-chip">{period_label}</span>
        <span class="brand-chip live">US Domestic</span>
        </div>''',
        unsafe_allow_html=True,
    )
    with b:
        page = st.radio(
            'Main navigation',
            ['Home', 'Predict Flight', 'Flight Analytics', 'Model Performance', 'About'],
            horizontal=True,
            label_visibility='collapsed',
            key='navigation',
        )

    if not (DATA / 'processed.parquet').exists() or not (RESULTS / 'metrics.json').exists() or not (ROOT / 'models/flight_delay_model.joblib').exists():
        st.error('Project artifacts are missing. Run preprocessing.py, eda.py and train_model.py from the project folder.')
        return

    page_slug = page.lower().replace(' ', '_')
    with st.container(key=f'motion_page_{page_slug}'):
        if page == 'Home':
            home()
        else:
            with st.container(key='page_surface'):
                {
                    'Predict Flight': prediction,
                    'Flight Analytics': analytics,
                    'Model Performance': performance,
                    'About': about,
                }[page]()

    st.markdown(
        f'''<footer class="footer">
        <span>FlightSense · INT234 Predictive Analytics · Educational estimates from {q['start_date']} to {q['end_date']} US DOT flight records.</span>
        <span>Obsidian &amp; Silver 3D Aviation UI</span>
        </footer>''',
        unsafe_allow_html=True,
    )


if __name__ == '__main__':
    main()
