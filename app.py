"""
CoBot Guard — app.py
Run:  python app.py
Open: http://localhost:5000

Two-layer detection per joint (J0-J5):

LAYER 1 — AUTOENCODER (unsupervised anomaly detection)
  - One autoencoder per joint, trained on healthy data only
  - Each AE watches 3 sensors: Current_Jx, Temperature_Jx, Speed_Jx
  - Input: 20-row sliding windows (captures temporal patterns)
  - Threshold = max reconstruction error on 2000 held-out healthy rows
  - Score 0-100: score > 50 = pattern never seen in healthy data

LAYER 2 — TREND DETECTION
  - Rolling mean of AE score (window=100): smoothed anomaly trend
  - Linear regression slope over rolling window: is score rising?
  - Rolling mean of raw sensor values: early warning before threshold hit
  - Trend status: RISING / STABLE / FALLING per joint

API endpoints:
  GET  /              → index.html
  GET  /api/stream    → all rows pre-scored + trend data as JSON
  GET  /api/thresholds→ joint config, baselines, healthy ranges
  POST /api/chat      → Groq LLM grounded in anomaly + trend context
"""

import os
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
app = Flask(__name__, static_folder='.')

# ── Config ────────────────────────────────────────────────────
WINDOW  = 20    # AE sliding window size (rows)
TREND_W = 100   # trend rolling window (rows)
JOINTS  = ['J0', 'J1', 'J2', 'J3', 'J4', 'J5']
TEMP_KEY = ['Temperature_T0', 'Temperature_J1', 'Temperature_J2',
            'Temperature_J3', 'Temperature_J4', 'Temperature_J5']

def joint_features(idx):
    """3 sensors per joint: Current, Temperature, Speed."""
    j = JOINTS[idx]
    return [f'Current_{j}', TEMP_KEY[idx], f'Speed_{j}']

JOINT_META = {
    'J0': {'name': 'Base Rotation',      'color': '#00d4ff'},
    'J1': {'name': 'Lower Arm',          'color': '#ff3355'},
    'J2': {'name': 'Upper Arm',          'color': '#ffaa00'},
    'J3': {'name': 'Wrist Rotation',     'color': '#00e676'},
    'J4': {'name': 'Wrist Bend',         'color': '#a78bfa'},
    'J5': {'name': 'End Effector Twist', 'color': '#ff6b35'},
}

# Known anomaly context (from data analysis)
ANOMALY_CONTEXT = {
    'J1': {
        'issue':   'Electrical Overload',
        'what':    'Joint 1 (Lower Arm) drew 5.98A — 24% above its normal max of 4.82A.',
        'why':     'Worn motor bearings create mechanical resistance, forcing the motor to draw excess current. Like a car engine straining with seized wheel bearings.',
        'predict': 'Motor driver failure within ~30 production cycles if load not reduced.',
        'action':  'Inspect Joint 1 motor bearings and driver board. Reduce load immediately.',
    },
    'J3': {
        'issue':   'Overheating',
        'what':    'Joint 3 (Wrist Rotation) reached 50°C — 7°C above its normal max of 43°C.',
        'why':     'Cooling fan failure or blocked airflow. Without cooling, heat builds up faster than it dissipates. Like a car with a broken radiator fan.',
        'predict': 'Thermal shutdown at 55°C — likely within the current shift if not fixed.',
        'action':  'Check Joint 3 cooling fan, airflow, and thermal paste immediately.',
    },
}

# ── Load Data ─────────────────────────────────────────────────
print("Loading data...")
healthy = pd.read_csv('training_data.csv')
actual  = pd.read_csv('actual_data.csv')
healthy.columns = healthy.columns.str.strip()
actual.columns  = actual.columns.str.strip()
train = healthy.head(8000)   # 80% — train AE
val   = healthy.tail(2000)   # 20% — set threshold, check false positive rate

# ── AE Helpers ────────────────────────────────────────────────
def make_windows(X):
    return np.array([X[i:i+WINDOW].flatten() for i in range(len(X) - WINDOW)])

def map_to_rows(err_w, n_rows):
    r = np.zeros(n_rows); c = np.zeros(n_rows)
    for i, e in enumerate(err_w):
        ci = i + WINDOW // 2
        if ci < n_rows: r[ci] += e; c[ci] += 1
    with np.errstate(invalid='ignore'):
        return np.where(c > 0, r / c, 0.0)

# ── Trend Helper ─────────────────────────────────────────────
def rolling_slope(arr, window=TREND_W):
    """
    Linear regression slope over a rolling window.
    Positive value = signal rising (getting worse).
    """
    slopes = np.zeros(len(arr))
    x = np.arange(window)
    for i in range(window, len(arr)):
        slopes[i] = np.polyfit(x, arr[i-window:i], 1)[0]
    return slopes

# ── Train One AE Per Joint + Compute Trends ───────────────────
models  = {}
scores  = {}
trends  = {}

print("Training autoencoders + computing trends (6 joints, ~30s)...")
for idx, j in enumerate(JOINTS):
    feats     = joint_features(idx)
    col_means = train[feats].mean()

    scaler = StandardScaler()
    Xt = scaler.fit_transform(train[feats].fillna(col_means))
    Xv = scaler.transform(val[feats].fillna(col_means))
    Xa = scaler.transform(actual[feats].fillna(col_means))

    Xt_w = make_windows(Xt)
    Xv_w = make_windows(Xv)
    Xa_w = make_windows(Xa)
    n    = Xt_w.shape[1]   # 60 = WINDOW × 3 sensors

    ae = MLPRegressor(
        hidden_layer_sizes=(n // 3, 3, n // 3),
        activation='tanh', max_iter=300,
        random_state=42, learning_rate_init=0.001, verbose=False
    )
    ae.fit(Xt_w, Xt_w)

    # AE threshold = val_max → zero false negatives design
    ve_w      = np.mean((Xv_w - ae.predict(Xv_w))**2, axis=1)
    threshold = float(map_to_rows(ve_w, len(val)).max())

    # AE score for actual data (0-100)
    ae_w    = np.mean((Xa_w - ae.predict(Xa_w))**2, axis=1)
    raw_err = map_to_rows(ae_w, len(actual))
    ae_score = np.clip(raw_err / threshold * 50, 0, 100)

    # ── TREND LAYER ──────────────────────────────────────────
    # 1. Rolling mean of AE score — smoothed anomaly signal
    ae_smooth = pd.Series(ae_score).rolling(TREND_W, min_periods=1).mean().values

    # 2. Rolling slope of AE score — is it rising?
    ae_slope  = rolling_slope(ae_score, TREND_W)

    # 3. Rolling mean of raw sensor values — early warning
    curr_series = pd.to_numeric(actual[feats[0]], errors='coerce')
    temp_series = pd.to_numeric(actual[feats[1]], errors='coerce')
    spd_series  = pd.to_numeric(actual[feats[2]], errors='coerce')

    curr_roll = curr_series.rolling(TREND_W, min_periods=1).mean().values
    temp_roll = temp_series.rolling(TREND_W, min_periods=1).mean().values
    spd_roll  = spd_series.rolling(TREND_W, min_periods=1).mean().values

    # 4. Healthy rolling baseline (from val data)
    curr_base = float(pd.to_numeric(val[feats[0]], errors='coerce')
                      .rolling(TREND_W).mean().mean())
    temp_base = float(pd.to_numeric(val[feats[1]], errors='coerce')
                      .rolling(TREND_W).mean().mean())

    # 5. Overall trend status
    late_slope     = float(ae_slope[min(200, len(ae_slope)):].mean()) if len(ae_slope) > 200 else 0.0
    trend_status   = ("RISING" if late_slope > 0.002
                      else "STABLE" if abs(late_slope) <= 0.002
                      else "FALLING")

    models[j] = {
        'threshold':  threshold,
        'healthy_max': {
            'current': round(float(train[feats[0]].max()), 3),
            'temp':    round(float(train[feats[1]].max()), 3),
            'speed':   round(float(train[feats[2]].max()), 3),
        },
        'curr_base':   round(curr_base, 3),
        'temp_base':   round(temp_base, 3),
        'trend_status':trend_status,
        'late_slope':  round(late_slope, 5),
    }
    scores[j] = ae_score.tolist()
    trends[j] = {
        'ae_smooth':  ae_smooth.tolist(),
        'ae_slope':   ae_slope.tolist(),
        'curr_roll':  [round(float(v), 3) if not np.isnan(v) else 0.0 for v in curr_roll],
        'temp_roll':  [round(float(v), 3) if not np.isnan(v) else 0.0 for v in temp_roll],
        'spd_roll':   [round(float(v), 3) if not np.isnan(v) else 0.0 for v in spd_roll],
    }

    print(f"  {j} ({JOINT_META[j]['name']:20s}): "
          f"AE_peak={ae_score.max():.0f}/100, "
          f"trend={trend_status}, slope={late_slope:.4f}")

print("All models + trends ready.\n")

# ── Pre-build Stream Payload (every 2nd row = 5000 points) ────
STEP = 2
stream_rows = []
for i in range(0, len(actual), STEP):
    row   = actual.iloc[i]
    entry = {
        'num':  int(row['Num']),
        'stop': int(row['Robot_ProtectiveStop']),
        'sensors': {},   # raw values per joint
        'scores':  {},   # AE anomaly score 0-100
        'trend':   {},   # trend data per joint
    }
    for idx2, j in enumerate(JOINTS):
        feats = joint_features(idx2)
        entry['sensors'][j] = {
            'current': round(float(row[feats[0]]), 3),
            'temp':    round(float(row[feats[1]]), 3),
            'speed':   round(float(row[feats[2]]), 3),
        }
        entry['scores'][j] = round(float(scores[j][i]), 2)
        entry['trend'][j]  = {
            # smoothed AE score (trend line on main chart)
            'smooth': round(float(trends[j]['ae_smooth'][i]), 2),
            # slope: positive = rising, show as trend arrow in UI
            'slope':  round(float(trends[j]['ae_slope'][i]),  4),
            # rolling sensor means (early warning on detail chart)
            'curr_roll': trends[j]['curr_roll'][i],
            'temp_roll': trends[j]['temp_roll'][i],
            'spd_roll':  trends[j]['spd_roll'][i],
        }
    stream_rows.append(entry)

print(f"Stream payload ready: {len(stream_rows)} rows\n")

# ── Routes ────────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/api/stream')
def api_stream():
    """All pre-scored + trend-annotated rows. Frontend replays them live."""
    return jsonify(stream_rows)

@app.route('/api/thresholds')
def api_thresholds():
    """Joint config: names, colors, healthy baselines, trend status."""
    out = {}
    for j in JOINTS:
        out[j] = {
            'name':         JOINT_META[j]['name'],
            'color':        JOINT_META[j]['color'],
            'ae_threshold': 50.0,
            'healthy_max':  models[j]['healthy_max'],
            'curr_base':    models[j]['curr_base'],
            'temp_base':    models[j]['temp_base'],
            'trend_status': models[j]['trend_status'],
            'late_slope':   models[j]['late_slope'],
            'context':      ANOMALY_CONTEXT.get(j, None),
            'features':     joint_features(JOINTS.index(j)),
        }
    return jsonify(out)

@app.route('/api/chat', methods=['POST'])
def api_chat():
    """
    Chat grounded in detected anomalies + trend data.
    Body: { question, anomaly_log, history }
    """
    data     = request.json
    question = data.get('question', '')
    log      = data.get('anomaly_log', [])
    history  = data.get('history', [])

    # Build anomaly + trend summary for LLM context
    log_text = '\n'.join([
        f"Row {e['row']}: Joint {e['joint']} ({e['name']}) — "
        f"AE score {e['score']:.0f}/100 — {e['issue']} — trend: {e['trend_status']}"
        for e in log[-10:]
    ]) if log else 'No anomalies detected yet.'

    trend_summary = '\n'.join([
        f"  {j} ({JOINT_META[j]['name']}): "
        f"trend={models[j]['trend_status']}, slope={models[j]['late_slope']}"
        for j in JOINTS
    ])

    system = f"""You are a maintenance assistant for a FANUC CR-7iA/L collaborative robot.
Talk to a maintenance worker. Plain English only. No jargon.

The system uses TWO detection layers:
1. Autoencoder (ML): trained on healthy data only. Score > 50/100 = pattern never seen in normal operation.
2. Trend detection: rolling slope of anomaly score. RISING = getting worse over time.

All 6 joints monitored (J0=Base, J1=Lower Arm, J2=Upper Arm, J3=Wrist, J4=Wrist Bend, J5=End Effector).
Each joint watches: Current (Amps), Temperature (°C), Speed.

Overall trend status per joint:
{trend_summary}

Recent anomaly log (last 10 events):
{log_text}

Rules: plain language, analogies welcome, end with ONE action,
max 100 words, say "verify with engineer" before stop/run decisions."""

    msgs = [{'role': 'system', 'content': system}]
    for h in history:
        msgs.append({'role': h['role'], 'content': h['content']})
    msgs.append({'role': 'user', 'content': question})

    try:
        client = Groq(api_key=os.getenv('GROQ_API_KEY'))
        resp   = client.chat.completions.create(
            model='llama-3.1-8b-instant',
            messages=msgs, temperature=0.2, max_tokens=180
        )
        return jsonify({'answer': resp.choices[0].message.content})
    except Exception as e:
        return jsonify({'answer': f'Chat error: {str(e)}'}), 500

if __name__ == '__main__':
    print("CoBot Guard running at http://localhost:5000")
    app.run(debug=False, port=5000)