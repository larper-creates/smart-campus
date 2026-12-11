
"""
Smart Campus Operations - CODERED'26
app.py  |  Streamlit Dashboard & Visuals  (Akshita Dubey)

Run:   streamlit run app.py

What it shows
  1. Room heatmap      - waste (actual - expected kWh) per room per hour
  2. Live alerts       - ranked waste alerts with plain-language "why"
  3. Approve / Reject  - human stays in control; unsafe actions are blocked
  4. Training loss     - model training loss chart (from Abhigyan's train_model.py)
  5. Savings summary   - kWh, Rs and CO2 (Sai's calculator.py maths)

Works standalone with simulated data. It automatically picks up teammates'
files if they sit in the same folder:
  demo_scenarios.csv  (Palak)    -> columns: room,hour,actual_kwh,expected_kwh,scheduled,booked,note
  loss_history.csv    (Abhigyan) -> columns: epoch,loss   (optional: val_loss)
  predictions.csv     (Abhigyan) -> columns: room,hour,actual_kwh,expected_kwh,scheduled,booked
"""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Smart Campus Operations", page_icon="⚡", layout="wide")

BASE = Path(__file__).parent
RATE_RS_PER_KWH = 8.0      # Rs per unit (matches calculator.py)
CO2_KG_PER_KWH = 0.82      # approx. India grid emission factor
WASTE_THRESHOLD = 0.8      # kWh above expected before we raise an alert
ROOMS = ["Lab 101", "Lab 102", "Lab 201", "Class 301", "Class 302",
         "Seminar Hall", "Library", "Server Room"]
HOURS = list(range(8, 22))  # 8 AM - 9 PM


# ----------------------------------------------------------------------------
# Data loading (teammate files first, simulated fallback)
# ----------------------------------------------------------------------------
def simulate_data(seed: int = 7) -> pd.DataFrame:
    """Simulated hourly room data with a few injected waste events."""
    rng = np.random.default_rng(seed)
    rows = []
    for room in ROOMS:
        base = {"Lab 101": 3.0, "Lab 102": 3.0, "Lab 201": 3.5, "Class 301": 1.6,
                "Class 302": 1.6, "Seminar Hall": 2.4, "Library": 2.8,
                "Server Room": 4.0}[room]
        for h in HOURS:
            in_class = (9 <= h < 16) and room != "Library"
            if room == "Server Room":
                scheduled = True
            elif room == "Library":
                scheduled = 9 <= h < 20
            else:
                scheduled = in_class
            expected = base * (1.0 if scheduled else 0.25)
            actual = expected + rng.normal(0, 0.12)
            rows.append([room, h, actual, expected, scheduled, False, ""])
    df = pd.DataFrame(rows, columns=["room", "hour", "actual_kwh", "expected_kwh",
                                     "scheduled", "booked", "note"])

    def inject(room, hours, extra, note, booked=False):
        m = (df.room == room) & (df.hour.isin(hours))
        df.loc[m, "actual_kwh"] += extra
        df.loc[m, "note"] = note
        df.loc[m, "booked"] = booked

    inject("Lab 101", [17, 18, 19, 20], 2.4, "AC + PCs still ON after last class")
    inject("Class 302", [16, 17, 18], 1.5, "AC + lights ON in empty room")
    inject("Lab 201", [12, 13], 2.0, "Spike during class - possible fault", booked=False)
    inject("Seminar Hall", [18, 19], 1.8, "Evening event booked - cooling in use", booked=True)
    inject("Server Room", [14, 15], 1.2, "Standby load above normal")
    df["actual_kwh"] = df["actual_kwh"].clip(lower=0).round(2)
    df["expected_kwh"] = df["expected_kwh"].round(2)
    return df


@st.cache_data
def load_data(source: str) -> tuple[pd.DataFrame, str]:
    if source == "Demo scenarios (Palak)" and (BASE / "demo_scenarios.csv").exists():
        df = pd.read_csv(BASE / "demo_scenarios.csv")
        label = "demo_scenarios.csv"
    elif source == "Model predictions (Abhigyan)" and (BASE / "predictions.csv").exists():
        df = pd.read_csv(BASE / "predictions.csv")
        label = "predictions.csv"
    else:
        return simulate_data(), "simulated data"
    for col, default in [("scheduled", False), ("booked", False), ("note", "")]:
        if col not in df.columns:
            df[col] = default
    df["scheduled"] = df["scheduled"].astype(bool)
    df["booked"] = df["booked"].astype(bool)
    df["note"] = df["note"].fillna("")
    return df, label


@st.cache_data
def load_loss() -> tuple[pd.DataFrame, str]:
    p = BASE / "loss_history.csv"
    if p.exists():
        return pd.read_csv(p), "loss_history.csv"
    epochs = np.arange(1, 41)
    rng = np.random.default_rng(3)
    loss = 2.4 * np.exp(-epochs / 9) + 0.12 + rng.normal(0, 0.012, len(epochs))
    val = 2.5 * np.exp(-epochs / 9) + 0.17 + rng.normal(0, 0.02, len(epochs))
    return pd.DataFrame({"epoch": epochs, "loss": loss, "val_loss": val}), "simulated curve"


# ----------------------------------------------------------------------------
# Logic
# ----------------------------------------------------------------------------
def build_alerts(df: pd.DataFrame) -> pd.DataFrame:
    """Group consecutive waste hours per room into one alert."""
    d = df.copy()
    d["waste"] = (d.actual_kwh - d.expected_kwh).round(2)
    flagged = d[d.waste > WASTE_THRESHOLD].sort_values(["room", "hour"])
    alerts = []
    for room, g in flagged.groupby("room"):
        kwh = g.waste.sum()
        # Safety rule: never suggest shutdown during a booking or a scheduled class
        in_booking = bool(g.booked.any())
        in_class = bool(g.scheduled.any())
        blocked = in_booking or in_class
        reason = ("Booked event in this slot" if in_booking
                  else "Room is scheduled / in use (class, exam or critical load)" if in_class else "")
        alerts.append({
            "room": room,
            "from": int(g.hour.min()),
            "to": int(g.hour.max()) + 1,
            "waste_kwh": round(kwh, 2),
            "rs": round(kwh * RATE_RS_PER_KWH, 2),
            "co2": round(kwh * CO2_KG_PER_KWH, 2),
            "note": g.note.iloc[0] or "Usage above expected",
            "blocked": blocked,
            "block_reason": reason,
        })
    return pd.DataFrame(alerts).sort_values("waste_kwh", ascending=False).reset_index(drop=True) \
        if alerts else pd.DataFrame()


def fmt_hour(h: int) -> str:
    return f"{(h - 1) % 12 + 1} {'AM' if h < 12 else 'PM'}"


def why_text(a) -> str:
    return (f"{a['room']} used about {a['waste_kwh']} kWh more than expected between "
            f"{fmt_hour(a['from'])} and {fmt_hour(a['to'])}. {a['note']}. "
            f"Estimated avoidable cost: Rs {a['rs']:.0f} and {a['co2']} kg CO2.")


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.title("⚡ Smart Campus")
st.sidebar.caption("CODERED'26  •  Predict • Detect • Explain • Recommend • Optimize")
source = st.sidebar.selectbox(
    "Data source",
    ["Simulated data", "Demo scenarios (Palak)", "Model predictions (Abhigyan)"],
)
df, data_label = load_data(source)
threshold = st.sidebar.slider("Waste alert threshold (kWh)", 0.2, 3.0, WASTE_THRESHOLD, 0.1)
WASTE_THRESHOLD = threshold
if st.sidebar.button("Reset decisions"):
    st.session_state.decisions = {}
st.sidebar.info("Human approval stays in control. Unsafe actions (class / exam / booking) "
                "are blocked automatically.")

if "decisions" not in st.session_state:
    st.session_state.decisions = {}

alerts = build_alerts(df)

# ----------------------------------------------------------------------------
# Header + KPIs
# ----------------------------------------------------------------------------
st.title("Smart Campus Operations Dashboard")
st.caption(f"Source: {data_label}. Results from simulated data are illustrative, "
           "not measured campus savings.")

total_waste = float(alerts.waste_kwh.sum()) if len(alerts) else 0.0
approved = [r for r, d in st.session_state.decisions.items() if d == "Approved"]
saved_kwh = float(alerts[alerts.room.isin(approved)].waste_kwh.sum()) if len(alerts) else 0.0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Waste detected", f"{total_waste:.1f} kWh")
c2.metric("Cost at risk", f"₹{total_waste * RATE_RS_PER_KWH:,.0f}")
c3.metric("CO₂ at risk", f"{total_waste * CO2_KG_PER_KWH:.1f} kg")
c4.metric("Saved via approvals", f"{saved_kwh:.1f} kWh",
          f"₹{saved_kwh * RATE_RS_PER_KWH:,.0f}")

tab1, tab2, tab3, tab4 = st.tabs(["🔥 Heatmap", "🚨 Live Alerts", "📉 Model Training", "📋 Decisions"])

# ----------------------------------------------------------------------------
# Tab 1 - Heatmap
# ----------------------------------------------------------------------------
with tab1:
    st.subheader("Room heatmap: waste = actual − expected (kWh)")
    view = st.radio("Show", ["Waste (kWh)", "Actual (kWh)", "Expected (kWh)"], horizontal=True)
    hm = df.copy()
    hm["Waste (kWh)"] = (hm.actual_kwh - hm.expected_kwh).round(2)
    hm["Actual (kWh)"] = hm.actual_kwh
    hm["Expected (kWh)"] = hm.expected_kwh
    hm["hour_label"] = hm.hour.map(fmt_hour)
    order = [fmt_hour(h) for h in sorted(hm.hour.unique())]
    scheme = "redyellowgreen" if view == "Waste (kWh)" else "blues"
    color = alt.Color(f"{view}:Q",
                      scale=alt.Scale(scheme=scheme, reverse=(view == "Waste (kWh)"),
                                      domainMid=0 if view == "Waste (kWh)" else None),
                      legend=alt.Legend(title="kWh"))
    chart = (
        alt.Chart(hm)
        .mark_rect(stroke="white", strokeWidth=1)
        .encode(
            x=alt.X("hour_label:O", sort=order, title="Hour"),
            y=alt.Y("room:N", title=None),
            color=color,
            tooltip=["room", "hour_label", "Actual (kWh)", "Expected (kWh)", "Waste (kWh)", "note"],
        )
        .properties(height=380)
    )
    st.altair_chart(chart, use_container_width=True)
    st.caption("Red = using more than expected. Green = using less than expected.")

    hourly = df.groupby("hour")[["actual_kwh", "expected_kwh"]].sum().reset_index()
    hourly["Hour"] = hourly.hour.map(fmt_hour)
    long = hourly.melt(["hour", "Hour"], var_name="Series", value_name="kWh")
    long["Series"] = long.Series.map({"actual_kwh": "Actual", "expected_kwh": "Expected"})
    line = alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("Hour:O", sort=order), y="kWh:Q", color="Series:N",
        tooltip=["Hour", "Series", "kWh"]).properties(height=260, title="Campus total: actual vs expected")
    st.altair_chart(line, use_container_width=True)

# ----------------------------------------------------------------------------
# Tab 2 - Live alerts with Approve / Reject
# ----------------------------------------------------------------------------
with tab2:
    st.subheader("Live alerts (ranked by waste)")
    if alerts.empty:
        st.success("No waste above the threshold. All rooms are operating as expected.")
    for i, a in alerts.iterrows():
        decision = st.session_state.decisions.get(a.room)
        with st.container(border=True):
            left, right = st.columns([4, 2])
            with left:
                sev = "🔴" if a.waste_kwh >= 4 else "🟠" if a.waste_kwh >= 2 else "🟡"
                st.markdown(f"**{sev} {a.room}**  •  {fmt_hour(a['from'])} – {fmt_hour(a['to'])}")
                st.write(why_text(a))
                if a.blocked:
                    st.error(f"🛑 Safety check: shutdown blocked. {a.block_reason}.")
                else:
                    st.success(f"✅ Safety check passed. Suggested action: switch off AC/lights/PCs "
                               f"in {a.room} from {fmt_hour(a['from'])}.")
            with right:
                st.metric("Waste", f"{a.waste_kwh} kWh", f"₹{a.rs:.0f}", delta_color="inverse")
                if decision:
                    st.info(f"Decision: **{decision}**")
                else:
                    b1, b2 = st.columns(2)
                    if b1.button("Approve", key=f"ap_{a.room}", disabled=bool(a.blocked),
                                 type="primary", use_container_width=True):
                        st.session_state.decisions[a.room] = "Approved"
                        st.rerun()
                    if b2.button("Reject", key=f"rj_{a.room}", use_container_width=True):
                        st.session_state.decisions[a.room] = "Rejected"
                        st.rerun()

# ----------------------------------------------------------------------------
# Tab 3 - Training loss
# ----------------------------------------------------------------------------
with tab3:
    st.subheader("Energy predictor: training loss")
    loss_df, loss_label = load_loss()
    st.caption(f"Source: {loss_label}")
    lc = loss_df.set_index("epoch")
    st.line_chart(lc, height=320)
    cols = st.columns(3)
    cols[0].metric("Epochs", int(loss_df.epoch.max()))
    cols[1].metric("Final train loss", f"{loss_df.loss.iloc[-1]:.3f}")
    if "val_loss" in loss_df.columns:
        cols[2].metric("Final val loss", f"{loss_df.val_loss.iloc[-1]:.3f}")

    # Model quality of the expected-energy column in the current data
    err = (df.actual_kwh - df.expected_kwh).abs()
    st.caption(f"Mean absolute gap between actual and expected usage in the current data: "
               f"{err.mean():.2f} kWh (includes injected waste).")

# ----------------------------------------------------------------------------
# Tab 4 - Decisions log
# ----------------------------------------------------------------------------
with tab4:
    st.subheader("Approval log")
    if not st.session_state.decisions:
        st.write("No decisions yet. Approve or reject an alert in the Live Alerts tab.")
    else:
        log = alerts[alerts.room.isin(st.session_state.decisions)].copy()
        log["decision"] = log.room.map(st.session_state.decisions)
        log["saved_kwh"] = np.where(log.decision == "Approved", log.waste_kwh, 0.0)
        log["saved_rs"] = (log.saved_kwh * RATE_RS_PER_KWH).round(0)
        log["saved_co2_kg"] = (log.saved_kwh * CO2_KG_PER_KWH).round(2)
        show = log[["room", "from", "to", "decision", "saved_kwh", "saved_rs", "saved_co2_kg"]]
        st.dataframe(show, use_container_width=True, hide_index=True)
        st.download_button("Download log (CSV)", show.to_csv(index=False),
                           "decisions_log.csv", "text/csv")
