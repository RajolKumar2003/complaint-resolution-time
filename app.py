from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from model import CATEGORIES, EDGES, survival_curve

ROOT = Path(__file__).parent


@st.cache_resource
def load():
    return joblib.load(ROOT / "models" / "model.joblib")


bundle = load()
choices = bundle["choices"]

st.title("When will this 311 complaint be closed?")
st.caption("Estimates from New York City 311 complaints created in 2026.")


def pick(label, column, frame):
    value = st.selectbox(label, sorted(frame[column].astype(str).unique()))
    return value, frame[frame[column].astype(str) == value]


agency, rows = pick("Agency", "agency", choices)
complaint, rows = pick("Complaint type", "complaint_type", rows)
descriptor, rows = pick("Details", "descriptor", rows)
location, _ = pick("Location type", "location_type", rows)
borough = st.selectbox("Borough", sorted(bundle["levels"]["borough"]))
zip_code = st.selectbox("ZIP code", sorted(bundle["levels"]["incident_zip"]))
channel = st.selectbox("Reported by", sorted(bundle["levels"]["open_data_channel_type"]))
date = st.date_input("Date reported")
hour = st.slider("Hour reported", 0, 23, 12)
repeats = st.number_input("Same complaints at this address in the last 30 days", 0, 500, 0)
backlog = st.number_input("Open complaints with this agency", 0, value=int(bundle["backlog"][agency]))

values = {"agency": agency, "complaint_type": complaint, "descriptor": descriptor,
          "location_type": location, "incident_zip": zip_code, "borough": borough,
          "open_data_channel_type": channel, "hour": hour, "weekday": date.weekday(),
          "repeats_30d": repeats, "backlog": backlog}
row = pd.DataFrame([values])
for column in CATEGORIES:
    row[column] = pd.Categorical(row[column], categories=bundle["levels"][column])

closed = 1 - survival_curve(bundle["booster"], row)[0]
day = st.select_slider("Closed within how many days?", options=EDGES[1:], value=7)
st.metric(f"Chance of closing within {day} days", f"{closed[EDGES.index(day)]:.0%}")
st.line_chart(pd.DataFrame({"days": EDGES, "chance closed": np.round(closed, 3)}), x="days", y="chance closed")
