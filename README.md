# 🤖 AI-Powered Data Quality Checker

A Python tool that automatically detects data quality issues in any dataset
and uses an LLM (OpenAI GPT) to explain each issue in plain English
with actionable fix recommendations — built for Data Engineers.

## What It Checks
- ❌ Missing / Null Values
- ❌ Negative Values in Numeric Columns
- ❌ Statistical Outliers (Z-score method)
- ❌ Duplicate Records
- ❌ Schema / Type Drift
- ❌ Domain / Referential Violations

## Tech Stack
- Python 3.10+
- Pandas & NumPy — data profiling & statistical checks
- OpenAI GPT-4o-mini — AI-powered issue explanation & fix recommendations

## Setup
```bash
pip install -r requirements.txt
```

Add your OpenAI API key in `data_quality_checker.py`:
```python
client = OpenAI(api_key="YOUR_OPENAI_API_KEY")
```

## Run
```bash
python data_quality_checker.py
```

## Sample Output
```
======================================================
       AI-POWERED DATA QUALITY REPORT
       Generated: 2026-06-02 10:30:00
======================================================

📊 Dataset: 8 rows × 7 columns

⚠️  4 Issue(s) Detected:

#    CHECK                  COLUMN             SEVERITY   DETAIL
---------------------------------------------------------------------
1    Missing Values         name               MEDIUM     1 null(s) found (12.5%)
2    Missing Values         email              MEDIUM     1 null(s) found (12.5%)
3    Negative Values        salary             HIGH       1 negative value(s) detected
4    Statistical Outlier    salary             HIGH       1 extreme outlier(s) detected

======================================================
🤖 AI ANALYSIS & RECOMMENDATIONS
======================================================
Overall Health: ⚠️ WARNING — 2 HIGH severity issues require immediate attention...
```

## Use Cases
- Pre-ingestion validation in ADF / Airflow pipelines
- Bronze → Silver layer quality gate in medallion architecture
- Automated alerting before data reaches Snowflake / Synapse

## Author
Mohammed Malik Hussain — Data Engineer | Azure · Databricks · Snowflake · GenAI
