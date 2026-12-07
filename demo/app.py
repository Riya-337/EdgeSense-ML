"""EdgeSense live demo: generate a fresh 1-second pump window, score it with the trained model,
and see where the edge-cloud rule would run it.

Run locally:  pip install -r demo/requirements.txt && streamlit run demo/app.py
"""
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import simulate_dataset as sim  # noqa: E402
from features import FEATURE_NAMES  # noqa: E402

FRESH_SEED0 = 900_000_000  # training used seeds below 100,000,000, so every demo window is new to the model

# Edge-cloud rule of the team's decision engine (edgecloud/decision_engine.py in the team repo), reproduced here.
MAX_LATENCY_MS = 100.0
EMERGENCY_VIB_PEAK = 9.0

FEATURE_GROUPS = {
    "Vibration": FEATURE_NAMES[:10],
    "Motor current and voltage": FEATURE_NAMES[10:15],
    "Shaft speed and bearing bands": FEATURE_NAMES[15:21],
}

st.set_page_config(page_title="EdgeSense: pump fault detection", page_icon="⚙️", layout="wide")


@st.cache_resource
def load_model():
    bundle = joblib.load(ROOT / "model.joblib")
    model = bundle["model"]
    return model, list(model.feature_names_in_)


def route(vib_peak: float, cloud_up: bool, latency_ms: float) -> tuple[str, str]:
    if vib_peak >= EMERGENCY_VIB_PEAK:
        return "Edge", f"Emergency: vibration peak {vib_peak:.2f} g ≥ {EMERGENCY_VIB_PEAK} g, act locally with no network delay."
    if not cloud_up:
        return "Edge", "Cloud unreachable: fall back to the local edge container."
    if latency_ms > MAX_LATENCY_MS:
        return "Edge", f"Network degraded: cloud latency {latency_ms:.0f} ms > {MAX_LATENCY_MS:.0f} ms, fall back to the edge."
    return "Cloud", f"Normal: cloud latency {latency_ms:.0f} ms ≤ {MAX_LATENCY_MS:.0f} ms, send to the Azure model service."


model, cols = load_model()
faults = sorted(sim.FAULTS)
healthy = [h for h in sim.HEALTHY]

# ---------------------------------------------------------------- header
st.title("EdgeSense: fault detection for industrial pumps")
st.markdown(
    "Every second, a centrifugal pump produces **5 vibration channels and 3-phase motor current and voltage at 20 kHz**. "
    "EdgeSense turns each 1-second window into **21 features** and a Random Forest decides *healthy* or *fault*. "
    "Pick a condition, generate a window the model has **never seen**, and watch the prediction and where it would run."
)
st.caption(
    "Windows come from the project's physics-style pump simulator with fresh random seeds (training used other seeds). "
    "They are simulated, not measurements of a real pump: see *Results on real data* below for how the model does on real pumps."
)

# ---------------------------------------------------------------- controls
left, right = st.columns([1, 1.4], gap="large")
with left:
    st.subheader("1. Choose the pump's condition")
    kind = st.radio("State", ["Fault", "Healthy"], horizontal=True)
    if kind == "Fault":
        fault = st.selectbox("Fault", faults, index=faults.index("Cavitation"))
        n_sev = sim.FAULTS[fault][0]
        sev_i = st.slider("Severity (1 = mildest)", 1, n_sev, n_sev) - 1 if n_sev > 1 else 0
        if n_sev == 1:
            st.caption("This fault has one severity level.")
        sev = (sev_i, n_sev)
    else:
        fault = st.selectbox("Healthy recording", healthy)
        sev = (0, 1)
    speed = st.select_slider("Pump speed", options=list(sim.SPEEDS), value="100%")
    hum = st.selectbox(
        "Neighbouring machines",
        ["None", "Hum like in training (50-200 Hz)", "Unfamiliar hum (60/120/180 Hz, 2x louder)"],
        help="Background hum from other machines was the project's main robustness problem: it first made the model "
             "flag 99.9% of healthy windows as faults.",
    )

    st.subheader("2. Network to the cloud")
    cloud_up = st.toggle("Cloud reachable", value=True)
    latency = st.slider("Cloud latency (ms)", 10, 400, 45, step=5, disabled=not cloud_up)

    if "seed" not in st.session_state:
        st.session_state.seed = FRESH_SEED0 + 1
    if st.button("Generate a new window", type="primary", width="stretch"):
        st.session_state.seed += 1

# ---------------------------------------------------------------- run
seed = st.session_state.seed
if hum == "None":
    hum_cfg = None
elif hum.startswith("Hum like"):
    hum_cfg = sim.draw_hum(seed, 1.0)
else:
    r = np.random.default_rng(seed + 7_000_001)
    hum_cfg = {"freqs": [60.0, 120.0, 180.0][: int(r.integers(1, 4))], "amp": float(r.uniform(0.05, 0.10)),
               "bb": float(r.uniform(0.03, 0.06))}

t0 = time.perf_counter()
feats = sim.make_window(fault, sev, sim.SPEEDS[speed], seed, hum_cfg)
t1 = time.perf_counter()
x = pd.DataFrame([feats], columns=FEATURE_NAMES)
p = float(model.predict_proba(x[cols])[0, 1])
t2 = time.perf_counter()
is_fault = p >= 0.5
truth_fault = fault not in sim.HEALTHY
target, why = route(float(x["vib_peak"].iloc[0]), cloud_up, latency)

with right:
    st.subheader("3. What EdgeSense decides")
    a, b, c = st.columns(3)
    a.metric("Prediction", "FAULT" if is_fault else "Healthy")
    b.metric("P(fault)", f"{p:.2f}")
    c.metric("Runs on", target)
    if is_fault == truth_fault:
        st.success(f"Correct: the window really is **{fault}**" + (f" (severity {sev[0] + 1} of {sev[1]})" if truth_fault else "") + ".")
    else:
        miss = "missed fault" if truth_fault else "false alarm"
        st.error(f"Wrong ({miss}): the window is **{fault}**. Known weak spots are mild faults and unfamiliar hum; "
                 "they are reported in the project's results rather than hidden.")
    st.info(f"**Routing:** {why}")
    st.caption(f"Window {seed - FRESH_SEED0} · signal simulation {1000 * (t1 - t0):.0f} ms · "
               f"model {1000 * (t2 - t1):.0f} ms on this server · P(fault) is the forest's vote share, not calibrated.")

    st.markdown("**The 21 features of this window**")
    tabs = st.tabs(list(FEATURE_GROUPS))
    for tab, (name, names) in zip(tabs, FEATURE_GROUPS.items()):
        with tab:
            st.dataframe(pd.DataFrame({"feature": names, "value": [float(x[n].iloc[0]) for n in names]}),
                         hide_index=True, width="stretch")

# ---------------------------------------------------------------- results
st.divider()
st.subheader("Results on real data")
r1, r2, r3 = st.columns(3)
r1.metric("Simulation-trained model on real pumps", "ROC AUC 0.57", help="Same real NLN-EMP test windows")
r2.metric("Trained on real data", "ROC AUC 0.87", "+0.30")
r3.metric("Healthy windows flagged under hum", "21.1%", "-78.8 pts vs 99.9%", delta_color="inverse")
st.markdown(
    "- Trained and scored on **6 public datasets** (NLN-EMP, Cardiff pump faults, SKAB, UCI hydraulic, KAIST, MathWorks pump), "
    "always on test conditions the model never trained on.\n"
    "- The simulator alone does **not** transfer to real pumps: real healthy recordings differ between sessions about as much "
    "as mild faults differ from healthy. A per-operating-point healthy baseline fixes most of that.\n"
    "- Hardest real faults: stator short (recall 0.36) and angular misalignment (0.75).\n\n"
    "Code and full reports: [github.com/Riya-337/EdgeSense-ML](https://github.com/Riya-337/EdgeSense-ML) · "
    "Team project with the edge-cloud gateway: [github.com/Riya-337/EdgeSense](https://github.com/Riya-337/EdgeSense)"
)
