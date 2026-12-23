# When will a 311 complaint be closed?

Predicts how long a New York City 311 complaint stays open, using complaints created from January to November 2026.

## Why survival analysis
Some complaints are still open, so their closing time is unknown. Dropping them makes the city look faster: the 90th percentile is about 31 days with open cases included and 17 days without them.

## Data and cleaning
3,671,146 raw rows, 3,611,118 after cleaning. Removed: 1,648 closed before they were created, 58,364 closed at the instant of creation, 16 marked closed without a date. 4.5% were still open at download time.

## Method
Each complaint is split into time intervals (up to 1, 3, 7, 14, 30 and 60 days). LightGBM predicts the chance of closing in each interval, and those are combined into a survival curve. Training only sees what was known on the cutoff date. Validation is August, test is September and October.

## Results (40,000 test complaints)
| Model | Concordance | Brier, 7 days |
|---|---|---|
| Kaplan-Meier by complaint type | 0.776 | 0.091 |
| Cox | 0.794 | - |
| LightGBM | 0.800 | 0.084 |

## Limits
- One city and one year, so seasonal behaviour in December is unseen.
- A closed complaint is not always a solved one: about 31% had the same complaint at the same address within 7 days.
- Times recorded as exactly midnight may be date only.

## Run
```
pip install -r requirements.txt
python download.py
python clean.py
python train.py
streamlit run app.py
```
