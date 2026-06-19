# Task 2: Exploratory Data Analysis — Ecuador Holidays & Events

## Dataset
`holidays_events.csv` — Ecuador public holidays and events from **March 2012 to December 2017**

| Column | Type | Description |
|--------|------|-------------|
| `date` | string → datetime | Date of the event |
| `type` | categorical | Holiday, Event, Additional, Transfer, Bridge, Work Day |
| `locale` | categorical | National, Local, Regional |
| `locale_name` | categorical | Country or city name |
| `description` | categorical | Name/description of the event |
| `transferred` | boolean | Whether the holiday was moved to another date |

---

## How to run

### Requirements
```bash
pip install pandas matplotlib seaborn scipy numpy
```

### Run the EDA script
```bash
python holidays_eda.py
```

> **Note:** Place `holidays_events.csv` in the same folder as the script before running.

Outputs:
- Console: structure summary, value distributions, chi-square test, anomaly flags, findings
- File: `holidays_eda_charts.png` — 9-panel visualization dashboard

---

## Key Findings

### 1. Structure
- 350 rows × 6 columns, **no missing values**
- `date` is stored as a string — cast to `datetime64` before any temporal analysis

### 2. Distributions
- **Holidays** dominate (63%); **National** and **Local** scope nearly equal
- **December** is the busiest month (71 records, 20% of all)
- **April–May** combined = 88 records; **September** is quietest (7)
- **Fridays & Mondays** are most common — reflects bridge-holiday scheduling

### 3. Anomalies
| Year | Event | Impact |
|------|-------|--------|
| 2016 | Terremoto Manabí (earthquake) | 31 consecutive daily Event rows → 2016 count = 86 (avg ~52) |
| 2014 | FIFA World Cup Brazil | 14 match-day Event rows in June–July |

### 4. Transfer logic
`transferred=True` rows (12) and `type=Transfer` rows (12) are **complementary pairs**, not overlapping — they encode the original holiday date and its moved replacement date respectively.

### 5. Data quality issues to address
- ⚠️ **38 duplicate dates** — multi-locale events share dates; never join to sales data on date alone
- ⚠️ **2012 is a partial year** (starts March) — exclude from year-over-year comparisons
- ⚠️ **Earthquake events distort 2016** — isolate before seasonal modelling
- ℹ️ **No numeric features** — dataset must be joined to a numeric source (e.g. store sales) for impact analysis

---

## Hypothesis tested
**Chi-square test — type vs locale association**  
Results show a statistically significant association (p < 0.05), meaning certain event types (e.g. Bridge, Work Day) are almost exclusively National, while Holiday is distributed across all locale levels.

---

## Files
```
.
├── holidays_events.csv       # Source dataset
├── holidays_eda.py           # EDA script (run this)
├── holidays_eda_charts.png   # Generated visualization dashboard
└── README.md                 # This file
```
