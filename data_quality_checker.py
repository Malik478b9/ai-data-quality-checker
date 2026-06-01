import pandas as pd
import numpy as np
from groq import Groq
from dotenv import load_dotenv
import os
import json
from datetime import datetime

load_dotenv()
client = Groq(api_key=os.environ.get("GROQ_API_KEY")) # Replace with your key

# ── SAMPLE DATA (simulates a pharma/financial pipeline dataset) ─────────────
def load_sample_data():
    np.random.seed(42)
    data = {
        "employee_id":   [101, 102, 103, 104, 105, 106, 107, 108],
        "name":          ["Malik", "Priya", "Rahul", None, "Sneha", "Arjun", "Divya", "Karan"],
        "department":    ["Engineering", "Finance", "HR", "Engineering", "Finance", "Engineering", "HR", "Finance"],
        "salary":        [85000, 92000, -5000, 78000, 150000000, 88000, 91000, 76000],  # anomalies injected
        "joining_date":  ["2022-01-15", "2021-06-10", "2023-03-01", "2020-11-20",
                          "2024-01-05", "2022-08-15", "2023-07-01", "2021-09-30"],
        "email":         ["malik@co.com", "priya@co.com", "rahul@co.com", "anon@co.com",
                          "sneha@co.com", "arjun@co.com", None, "karan@co.com"],
        "experience_yrs":[3, 5, 2, 4, 7, 3, 4, 6],
    }
    return pd.DataFrame(data)


# ── STEP 1: RUN DATA QUALITY CHECKS ────────────────────────────────────────
def run_dq_checks(df):
    issues = []

    # 1. Null / Missing Values
    null_counts = df.isnull().sum()
    for col, count in null_counts.items():
        if count > 0:
            pct = round((count / len(df)) * 100, 1)
            issues.append({
                "check": "Missing Values",
                "column": col,
                "severity": "HIGH" if pct > 20 else "MEDIUM",
                "detail": f"{count} null(s) found ({pct}% of rows)"
            })

    # 2. Negative Values in Numeric Columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        neg_count = (df[col] < 0).sum()
        if neg_count > 0:
            issues.append({
                "check": "Negative Values",
                "column": col,
                "severity": "HIGH",
                "detail": f"{neg_count} negative value(s) detected — invalid for '{col}'"
            })

    # 3. Statistical Anomalies (Z-score > 3)
    for col in numeric_cols:
        col_data = df[col].dropna()
        if len(col_data) > 2:
            mean, std = col_data.mean(), col_data.std()
            if std > 0:
                z_scores = ((df[col] - mean) / std).abs()
                outliers = df[z_scores > 3]
                if not outliers.empty:
                    issues.append({
                        "check": "Statistical Outlier",
                        "column": col,
                        "severity": "HIGH",
                        "detail": f"{len(outliers)} extreme outlier(s) detected (Z-score > 3). Values: {outliers[col].tolist()}"
                    })

    # 4. Duplicate Records
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        issues.append({
            "check": "Duplicate Rows",
            "column": "ALL",
            "severity": "MEDIUM",
            "detail": f"{dup_count} duplicate row(s) found"
        })

    # 5. Schema / Type Drift Check (date format validation)
    try:
        pd.to_datetime(df["joining_date"])
    except Exception as e:
        issues.append({
            "check": "Schema / Type Drift",
            "column": "joining_date",
            "severity": "HIGH",
            "detail": f"Date format inconsistency detected: {str(e)}"
        })

    # 6. Referential / Domain Check (department whitelist)
    valid_depts = {"Engineering", "Finance", "HR", "Sales", "Operations"}
    invalid_depts = df[~df["department"].isin(valid_depts)]["department"].unique()
    if len(invalid_depts) > 0:
        issues.append({
            "check": "Domain Violation",
            "column": "department",
            "severity": "MEDIUM",
            "detail": f"Invalid department value(s) found: {list(invalid_depts)}"
        })

    return issues


# ── STEP 2: AI EXPLANATION via OpenAI ──────────────────────────────────────
def explain_issues_with_ai(issues, df_shape):
    if not issues:
        return "✅ No data quality issues detected. Your dataset looks clean!"

    issues_text = json.dumps(issues, indent=2)
    prompt = f"""
You are a Senior Data Engineer reviewing a data quality report for a pipeline dataset.

Dataset: {df_shape[0]} rows × {df_shape[1]} columns

The following issues were automatically detected:
{issues_text}

Your task:
1. Summarize the overall data quality health (Good / Warning / Critical).
2. Explain each issue in plain English — what it means and why it matters for a data pipeline.
3. Suggest a concrete fix or transformation for each issue.
4. Give a priority order for resolving them.

Be concise, practical, and use data engineering terminology.
"""
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )
    return response.choices[0].message.content


# ── STEP 3: GENERATE REPORT ─────────────────────────────────────────────────
def generate_report(df, issues, ai_explanation):
    print("\n" + "="*65)
    print("       AI-POWERED DATA QUALITY REPORT")
    print(f"       Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*65)
    print(f"\n📊 Dataset: {df.shape[0]} rows × {df.shape[1]} columns\n")

    if not issues:
        print("✅ No issues detected!\n")
    else:
        print(f"⚠️  {len(issues)} Issue(s) Detected:\n")
        print(f"{'#':<4} {'CHECK':<22} {'COLUMN':<18} {'SEVERITY':<10} DETAIL")
        print("-"*85)
        for i, issue in enumerate(issues, 1):
            sev_icon = "🔴" if issue['severity'] == "HIGH" else "🟡"
            print(f"{i:<4} {issue['check']:<22} {issue['column']:<18} {sev_icon} {issue['severity']:<8} {issue['detail']}")

    print("\n" + "="*65)
    print("🤖 AI ANALYSIS & RECOMMENDATIONS")
    print("="*65)
    print(ai_explanation)
    print("\n" + "="*65)


# ── MAIN ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🔍 Loading dataset...")
    df = load_sample_data()

    print("⚙️  Running data quality checks...")
    issues = run_dq_checks(df)

    print("🤖 Sending issues to AI for analysis...")
    ai_explanation = explain_issues_with_ai(issues, df.shape)

    generate_report(df, issues, ai_explanation)
