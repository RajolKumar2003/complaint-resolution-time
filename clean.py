import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "complaints.parquet"
CATEGORIES = ["agency", "complaint_type", "descriptor", "location_type",
              "incident_zip", "borough", "open_data_channel_type"]


def snapshot_time(files):
    info = RAW / "snapshot.json"
    if info.exists():
        stamp = pd.Timestamp(json.loads(info.read_text())["downloaded_at"])
    else:
        stamp = pd.Timestamp(max(f.stat().st_mtime for f in files), unit="s", tz="UTC")
    return stamp.tz_convert("America/New_York").tz_localize(None)


def load(files):
    frames = []
    for path in files:
        frame = pd.read_csv(path, dtype=str).drop(columns=["latitude", "longitude"])
        frame["created_date"] = pd.to_datetime(frame["created_date"])
        frame["closed_date"] = pd.to_datetime(frame["closed_date"])
        address = frame["incident_address"].str.upper().str.split().str.join(" ")
        place = address + "|" + frame["complaint_type"]
        # hashed to save memory; rows without an address get 0 and are ignored later
        frame["place"] = np.where(address.notna(), pd.util.hash_array(place.fillna("").to_numpy()), 0)
        frames.append(frame.drop(columns=["incident_address", "unique_key"]))
    return pd.concat(frames, ignore_index=True)


def prior_repeats(data, days=30):
    seconds = data["created_date"].to_numpy().astype("datetime64[s]").astype(np.int64)
    codes = pd.factorize(data["place"])[0].astype(np.int64)
    keys = codes * 10**10 + seconds
    ordered = np.sort(keys)
    count = np.searchsorted(ordered, keys) - np.searchsorted(ordered, keys - days * 86400)
    return np.where(data["place"] == 0, 0, count)


def agency_backlog(data):
    backlog = np.zeros(len(data), dtype=np.int64)
    for rows in data.groupby("agency").indices.values():
        created = data["created_date"].to_numpy()[rows]
        closed = data["closed_date"].to_numpy()[rows]
        opened_before = np.searchsorted(np.sort(created), created)
        closed_before = np.searchsorted(np.sort(closed[~np.isnat(closed)]), created)
        backlog[rows] = np.maximum(opened_before - closed_before, 0)
    return backlog


def repeat_after_closing(data, days=7):
    closed = data[(data["place"] != 0) & data["closed_date"].notna()]
    later = data.loc[data["place"] != 0, ["place", "created_date"]].sort_values("created_date")
    merged = pd.merge_asof(closed[["place", "closed_date"]].sort_values("closed_date"), later,
                           left_on="closed_date", right_on="created_date", by="place",
                           direction="forward", allow_exact_matches=False,
                           tolerance=pd.Timedelta(days=days))
    return float(merged["created_date"].notna().mean())


def main():
    files = sorted(RAW.glob("*.csv"))
    snapshot = snapshot_time(files)
    data = load(files)
    report = {"files": len(files), "raw_rows": len(data), "snapshot": str(snapshot)}

    before_created = data["closed_date"] < data["created_date"]
    instant = data["closed_date"] == data["created_date"]
    closed_without_date = (data["status"] == "Closed") & data["closed_date"].isna()
    report["dropped_closed_before_created"] = int(before_created.sum())
    report["dropped_closed_instantly"] = int(instant.sum())
    report["dropped_closed_without_date"] = int(closed_without_date.sum())
    data = data[~(before_created | instant | closed_without_date)].reset_index(drop=True)

    data.loc[data["closed_date"] > snapshot, "closed_date"] = pd.NaT
    data["repeats_30d"] = prior_repeats(data)
    data["backlog"] = agency_backlog(data)
    report["repeat_within_7d_of_closing"] = round(repeat_after_closing(data), 4)

    data["event"] = data["closed_date"].notna()
    end = data["closed_date"].fillna(snapshot)
    data["days"] = (end - data["created_date"]).dt.total_seconds() / 86400
    data["hour"] = data["created_date"].dt.hour
    data["weekday"] = data["created_date"].dt.dayofweek
    data[CATEGORIES] = data[CATEGORIES].fillna("Missing").astype("category")

    report["clean_rows"] = len(data)
    report["open_share"] = round(float(1 - data["event"].mean()), 4)
    data.drop(columns=["place", "status"]).to_parquet(CLEAN, index=False)
    (ROOT / "data" / "cleaning_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
