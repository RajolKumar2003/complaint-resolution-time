import http.client
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"
COLUMNS = [
    "unique_key", "created_date", "closed_date", "agency", "complaint_type",
    "descriptor", "location_type", "incident_zip", "incident_address",
    "borough", "open_data_channel_type", "status", "latitude", "longitude",
]
PAGE = 50000
MONTHS = [f"2026-{m:02d}-01" for m in range(1, 13)]
OUT = Path(__file__).parent / "data" / "raw"


def fetch(params, tries=10):
    url = URL + "?" + urllib.parse.urlencode(params)
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as response:
                return response.read()
        except (OSError, http.client.HTTPException) as error:
            if attempt == tries - 1:
                raise
            print("retrying:", error)
            time.sleep(10 * (attempt + 1))


def download_month(start, end):
    target = OUT / f"{start[:7]}.csv"
    if target.exists():
        print("skip", target.name)
        return
    part = target.with_suffix(".part")
    offset = 0
    with part.open("wb") as handle:
        while True:
            body = fetch({
                "$select": ",".join(COLUMNS),
                "$where": f"created_date >= '{start}' AND created_date < '{end}'",
                "$order": "unique_key",
                "$limit": PAGE,
                "$offset": offset,
            })
            header, _, rows = body.partition(b"\n")
            if offset == 0:
                handle.write(header + b"\n")
            if not rows.strip():
                break
            handle.write(rows)
            offset += PAGE
            print(target.name, "rows up to", offset)
    part.replace(target)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for start, end in zip(MONTHS, MONTHS[1:]):
        download_month(start, end)
    info = OUT / "snapshot.json"
    if not info.exists():
        info.write_text(json.dumps({"downloaded_at": datetime.now(timezone.utc).isoformat()}))
    print("done")


if __name__ == "__main__":
    main()
