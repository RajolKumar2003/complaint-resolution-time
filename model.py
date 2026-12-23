import numpy as np
import pandas as pd

EDGES = [0, 1, 3, 7, 14, 30, 60]
CATEGORIES = ["agency", "complaint_type", "descriptor", "location_type",
              "incident_zip", "borough", "open_data_channel_type"]
NUMERIC = ["hour", "weekday", "repeats_30d", "backlog"]
FEATURES = CATEGORIES + NUMERIC


def expand(data):
    """One row per complaint per time interval in which it was still open and observed."""
    parts = []
    for step, (start, end) in enumerate(zip(EDGES, EDGES[1:])):
        closed_here = data["event"] & (data["days"] > start) & (data["days"] <= end)
        at_risk = (data["days"] > start) & (closed_here | (data["days"] >= end))
        part = data.loc[at_risk, FEATURES].copy()
        part["step"] = step
        part["closed"] = closed_here[at_risk].astype(int)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def survival_curve(booster, data):
    alive = np.ones((len(data), len(EDGES)))
    for step in range(len(EDGES) - 1):
        hazard = booster.predict(data[FEATURES].assign(step=step))
        alive[:, step + 1] = alive[:, step] * (1 - hazard)
    return alive


def expected_days(alive):
    widths = np.diff(EDGES)
    return ((alive[:, :-1] + alive[:, 1:]) / 2 * widths).sum(axis=1)
