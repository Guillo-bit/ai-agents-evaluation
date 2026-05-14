# Hotel Reputation Analysis

Web application for analyzing hotel reputation from reviews and survey data.

## Requirements

- Python 3.10+

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python3 -m streamlit run app.py
```

## Features

- Upload CSV/Excel files with reviews and surveys
- Automatic sentiment analysis (keyword-based, deterministic)
- Topic classification
- Inconsistency detection (rating vs sentiment)
- KPI calculation: NPS, CSAT, CES, Arrival Score
- Interactive dashboard with Plotly charts
- Export to CSV and PDF
- Web scraping with fallback

## Data Format

### Reviews (CSV/Excel)
| Column | Type | Description |
|--------|------|-------------|
| review_text | str | Review content |
| rating | int 1-5 | Numeric rating |
| source | str | Review source |
| language | str | Language code |

### Surveys (CSV/Excel)
| Column | Type | Description |
|--------|------|-------------|
| nps_score | int 0-10 | Net Promoter Score |
| csat_score | int 1-5 | Customer Satisfaction |
| ces_score | int 1-5 | Customer Effort Score |
| arrival_score | int 1-5 | Arrival experience |
