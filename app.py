"""
CampusCare | Smart Campus Medical Clinic Analytics and Patient Visit Monitoring Dashboard
CHRIST University | Python, Streamlit, Pandas, NumPy, Plotly

Single-file app. Sections:
  1. Imports
  2. DATA LOGIC   - cleaning, validation and analysis functions (pure pandas / NumPy)
  3. UI THEME     - light and dark palettes, CSS and small HTML components
  4. APP          - file helpers, sidebar, filters and the 10 dashboard pages
"""
import html
import os
import re
import shutil
from datetime import date, datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st



# ============================================================================
# 2. DATA LOGIC
# ============================================================================

BASE_COLS = ["Visit_ID", "Visit_Date", "Visit_Time", "Patient_Category", "Age",
             "Health_Complaint", "Bed_Used", "Bed_Duration"]
PATIENT_TYPES = ["Student", "Faculty"]
KNOWN_COMPLAINTS = ["Fever", "Common Cold", "Cough", "Headache", "Stomach Pain",
                    "Body Pain", "Minor Injury", "General Weakness"]
COMPLAINT_GROUP = {
    "Fever": "Fever / Cold / Cough", "Common Cold": "Fever / Cold / Cough",
    "Cough": "Fever / Cold / Cough", "Headache": "General Symptoms",
    "Body Pain": "General Symptoms", "General Weakness": "General Symptoms",
    "Stomach Pain": "Digestive Complaint", "Minor Injury": "Minor Injury",
}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
            "Saturday", "Sunday"]
AGE_BINS = [0, 20, 26, 36, 46, 56, 200]
AGE_LABELS = ["Under 20", "20-25", "26-35", "36-45", "46-55", "56+"]
SEASON_OF_MONTH = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Summer",
                   4: "Summer", 5: "Summer", 6: "Monsoon", 7: "Monsoon",
                   8: "Monsoon", 9: "Monsoon", 10: "Post-monsoon",
                   11: "Post-monsoon"}
SEASON_ORDER = ["Summer", "Monsoon", "Post-monsoon", "Winter"]
PERIOD_ORDER = ["Morning (9-12)", "Afternoon (12-15)", "Late afternoon (15-18)"]


# ---------------------------------------------------------------- loading
def clean_and_prepare(raw: pd.DataFrame):
    """Validate raw records and add helper columns.
    Returns (clean_df, issues) where issues = {reason: number_of_rejected_rows}."""
    d = raw.copy()
    for c in BASE_COLS:
        if c not in d.columns:
            d[c] = np.nan
    d = d[BASE_COLS].copy()
    d["Visit_ID"] = d["Visit_ID"].astype(str)
    d["Visit_Date"] = pd.to_datetime(d["Visit_Date"], errors="coerce")
    t = pd.to_datetime(d["Visit_Time"].astype(str).str.strip().str[:5],
                       format="%H:%M", errors="coerce")
    d["Age"] = pd.to_numeric(d["Age"], errors="coerce")
    d["Bed_Duration"] = pd.to_numeric(d["Bed_Duration"], errors="coerce").fillna(0)
    d["Health_Complaint"] = d["Health_Complaint"].astype(str).str.strip()

    rules = {
        "Invalid or missing date": d["Visit_Date"].isna(),
        "Invalid or missing time (use HH:MM)": t.isna(),
        "Age outside 15-80": ~d["Age"].between(15, 80),
        "Patient type not Student/Faculty": ~d["Patient_Category"].isin(PATIENT_TYPES),
        "Missing complaint": d["Health_Complaint"].isin(["", "nan", "None"]),
        "Bed_Used must be Yes or No": ~d["Bed_Used"].isin(["Yes", "No"]),
        "Duplicate Visit_ID": d["Visit_ID"].duplicated(),
    }
    bad = pd.Series(False, index=d.index)
    issues = {}
    for reason, mask in rules.items():
        n = int(mask.sum())
        if n:
            issues[reason] = n
        bad |= mask
    d, t = d[~bad].copy(), t[~bad]

    d["Age"] = d["Age"].astype(int)
    d["Bed_Duration"] = np.where(d["Bed_Used"] == "Yes", d["Bed_Duration"], 0).astype(int)
    d["Date"] = d["Visit_Date"].dt.normalize()
    d["Hour"] = t.dt.hour.astype(int)
    d["Minute"] = t.dt.minute.astype(int)
    d["Month"] = d["Date"].dt.strftime("%Y-%m")
    d["Month_Label"] = d["Date"].dt.strftime("%b %Y")
    d["Weekday"] = d["Date"].dt.day_name()
    d["Week"] = d["Date"].dt.to_period("W").dt.start_time
    d["Season"] = d["Date"].dt.month.map(SEASON_OF_MONTH)
    d["Age_Group"] = pd.cut(d["Age"], bins=AGE_BINS, labels=AGE_LABELS,
                            right=False).astype(str)
    d["Period"] = np.select([d["Hour"] < 12, d["Hour"] < 15],
                            [PERIOD_ORDER[0], PERIOD_ORDER[1]], PERIOD_ORDER[2])
    d["Complaint_Group"] = d["Health_Complaint"].map(COMPLAINT_GROUP).fillna("Other")
    d["Visit_Start"] = d["Date"] + pd.to_timedelta(d["Hour"] * 60 + d["Minute"], unit="m")
    d["Bed_End"] = d["Visit_Start"] + pd.to_timedelta(d["Bed_Duration"], unit="m")
    return d.sort_values("Visit_Start").reset_index(drop=True), issues


# ---------------------------------------------------------------- helpers
def open_days(df) -> int:
    return int(df["Date"].nunique())


def latest_month_is_partial(df) -> bool:
    """True if the data stops well before the end of its final month
    (a 1-day gap is ignored because the clinic is closed on Sundays)."""
    if df.empty:
        return False
    last = df["Date"].max()
    return (last.days_in_month - last.day) >= 2


def monthly_summary(df, scope) -> pd.DataFrame:
    """Visits per month plus visits per OPEN day (fair for short months).
    `scope` = date-filtered data for all patient types (used to count open days)."""
    m = df.groupby("Month").size().rename("Visits").to_frame()
    m["Open days"] = scope.groupby("Month")["Date"].nunique().reindex(m.index)
    m["Visits per open day"] = (m["Visits"] / m["Open days"]).round(2)
    m["Month_Label"] = pd.to_datetime(m.index + "-01").strftime("%b %Y")
    return m.reset_index()


def complaint_rate_by_month(df, scope) -> pd.DataFrame:
    """Rows = months, columns = complaints, values = visits per open day."""
    pv = df.groupby(["Month", "Health_Complaint"]).size().unstack(fill_value=0)
    days = scope.groupby("Month")["Date"].nunique().reindex(pv.index)
    return pv.div(days, axis=0)


def complaint_alerts(df, scope, z_threshold=1.5) -> pd.DataFrame:
    """Months where a complaint ran unusually high compared with its own normal level."""
    rate = complaint_rate_by_month(df, scope)
    if len(rate) < 4:
        return pd.DataFrame()
    mean, sd = rate.mean(), rate.std(ddof=0).replace(0, np.nan)
    z = (rate - mean) / sd
    rows = []
    for month in z.index:
        for comp in z.columns:
            if z.loc[month, comp] >= z_threshold:
                rows.append({
                    "Month": month,
                    "Month_Label": pd.to_datetime(month + "-01").strftime("%b %Y"),
                    "Complaint": comp,
                    "Visits per open day": round(rate.loc[month, comp], 2),
                    "Normal level": round(mean[comp], 2),
                    "Times normal": round(rate.loc[month, comp] / mean[comp], 2),
                })
    out = pd.DataFrame(rows)
    return out.sort_values("Month", ascending=False).reset_index(drop=True) if len(out) else out


def recent_change(df, days=28) -> pd.DataFrame:
    """Per complaint: visits in the last `days` days versus the `days` before that."""
    if df.empty:
        return pd.DataFrame()
    end = df["Date"].max()
    cur = df[df["Date"] > end - pd.Timedelta(days=days)]
    prev = df[(df["Date"] <= end - pd.Timedelta(days=days))
              & (df["Date"] > end - pd.Timedelta(days=2 * days))]
    t = pd.DataFrame({"Last period": cur.groupby("Health_Complaint").size(),
                      "Previous period": prev.groupby("Health_Complaint").size()}).fillna(0).astype(int)
    t["Change %"] = np.where(t["Previous period"] > 0,
                             (t["Last period"] - t["Previous period"]) / t["Previous period"].replace(0, np.nan) * 100,
                             np.nan).round(1)
    t["Direction"] = np.select([t["Change %"] >= 15, t["Change %"] <= -15],
                               ["Rising", "Falling"], "Steady")
    return t.sort_values("Last period", ascending=False).reset_index()


def daily_series(df, scope) -> pd.DataFrame:
    """Visits per open day, with unusual-day flag (above mean + 2 SD)."""
    open_dates = pd.Index(sorted(scope["Date"].unique()))
    s = df.groupby("Date").size().reindex(open_dates, fill_value=0)
    out = s.rename("Visits").reset_index().rename(columns={"index": "Date"})
    out["7-day average"] = out["Visits"].rolling(7, min_periods=1).mean().round(2)
    mu, sd = out["Visits"].mean(), out["Visits"].std(ddof=0)
    out["Unusually high"] = out["Visits"] > mu + 2 * sd
    return out


def forecast_next_days(df, scope, n=7, lookback_weeks=8) -> pd.DataFrame:
    """Simple forecast: average visits for the same weekday over recent weeks."""
    daily = daily_series(df, scope)
    if len(daily) < 14:
        return pd.DataFrame()
    daily["Weekday"] = daily["Date"].dt.day_name()
    recent = daily[daily["Date"] > daily["Date"].max() - pd.Timedelta(weeks=lookback_weeks)]
    avg = recent.groupby("Weekday")["Visits"].mean()
    std = recent.groupby("Weekday")["Visits"].std(ddof=0).fillna(0)
    open_wd = set(scope["Weekday"].unique())
    rows, d = [], daily["Date"].max()
    while len(rows) < n:
        d = d + pd.Timedelta(days=1)
        wd = d.day_name()
        if wd in open_wd and wd in avg.index:
            rows.append({"Date": d, "Weekday": wd,
                         "Expected visits": round(avg[wd], 1),
                         "Likely range low": max(0, round(avg[wd] - std[wd])),
                         "Likely range high": round(avg[wd] + std[wd])})
    return pd.DataFrame(rows)


def bed_matrix(df, hours=range(9, 19)) -> pd.DataFrame:
    """Rows = dates, columns = hour marks, values = beds in use at hh:00."""
    dates = pd.Index(sorted(df["Date"].unique()))
    out = pd.DataFrame(0, index=dates, columns=list(hours))
    bed = df[df["Bed_Used"] == "Yes"]
    if bed.empty:
        return out
    start = bed["Hour"] * 60 + bed["Minute"]
    end = start + bed["Bed_Duration"]
    for h in hours:
        m = (start <= h * 60) & (end > h * 60)
        out[h] = bed[m].groupby("Date").size().reindex(dates, fill_value=0)
    return out


def bed_status(df, now, total_beds):
    """(occupied, available, occupancy %, table of beds currently in use)."""
    active = df[(df["Bed_Used"] == "Yes") & (df["Visit_Start"] <= now) & (df["Bed_End"] > now)]
    occ = min(len(active), total_beds)
    return occ, total_beds - occ, occ / total_beds * 100, active


def hourly_load(df, scope) -> pd.DataFrame:
    """Average visits per open day for each hour + a load level."""
    days = open_days(scope)
    hr = df.groupby("Hour").size().reindex(range(9, 18), fill_value=0)
    t = pd.DataFrame({"Hour": hr.index, "Total visits": hr.values})
    t["Average visits per open day"] = (t["Total visits"] / days).round(2)
    hi, lo = t["Average visits per open day"].quantile(0.75), t["Average visits per open day"].quantile(0.25)
    t["Load level"] = np.select([t["Average visits per open day"] >= hi,
                                 t["Average visits per open day"] <= lo],
                                ["High", "Low"], "Moderate")
    t["Time slot"] = t["Hour"].map(lambda h: f"{h:02d}:00-{h + 1:02d}:00")
    return t


# ---------------------------------------------------------------- insights
def build_insights(df, scope, total_beds):
    """Plain-language findings generated from the data."""
    if df.empty:
        return ["No records in the selected range."]
    out = []
    n_days = open_days(scope)
    out.append(f"**{len(df):,} visits** over **{n_days} open days** "
               f"(about {len(df) / n_days:.1f} visits per open day).")

    vc = df["Health_Complaint"].value_counts()
    top = vc.index[0]
    txt = f"**{top}** is the most common complaint ({vc.iloc[0] / len(df):.0%} of visits)"
    if len(vc) >= 3:
        txt += f", followed by {vc.index[1]} and {vc.index[2]}."
    out.append(txt)

    rate = complaint_rate_by_month(df, scope)
    if len(rate) >= 3 and top in rate.columns:
        pm = rate[top].idxmax()
        out.append(f"{top} visits were highest in **{pd.to_datetime(pm + '-01'):%B %Y}** "
                   f"({rate[top].max():.2f} per open day).")

    ms = monthly_summary(df, scope)
    if len(ms) >= 3:
        r = ms.loc[ms["Visits per open day"].idxmax()]
        q = ms.loc[ms["Visits per open day"].idxmin()]
        out.append(f"Busiest month: **{r['Month_Label']}** ({r['Visits per open day']} visits per open day); "
                   f"quietest: **{q['Month_Label']}** ({q['Visits per open day']}).")

    hr = df.groupby("Hour").size()
    h = int(hr.idxmax())
    out.append(f"The busiest hour is **{h:02d}:00-{h + 1:02d}:00**; "
               f"{(df['Hour'] < 12).mean():.0%} of visits happen before noon.")

    wd_days = scope.groupby("Weekday")["Date"].nunique()
    wd = (df.groupby("Weekday").size() / wd_days).dropna()
    if len(wd) > 1:
        out.append(f"**{wd.idxmax()}** is the busiest weekday "
                   f"({wd.max():.1f} visits per open day) and **{wd.idxmin()}** the quietest ({wd.min():.1f}).")

    ag = df["Age_Group"].value_counts()
    out.append(f"The largest age group is **{ag.index[0]}** ({ag.iloc[0] / len(df):.0%} of visits).")

    end = df["Date"].max()
    cur = (df["Date"] > end - pd.Timedelta(days=28)).sum()
    prev = ((df["Date"] <= end - pd.Timedelta(days=28)) & (df["Date"] > end - pd.Timedelta(days=56))).sum()
    if prev > 0:
        ch = (cur - prev) / prev * 100
        word = "up" if ch > 0 else "down"
        out.append(f"In the latest 4 weeks visits are **{word} {abs(ch):.0f}%** compared with the 4 weeks before.")

    bed = df[df["Bed_Used"] == "Yes"]
    if len(bed):
        mat = bed_matrix(df)
        peak = int(mat.max(axis=1).max())
        full_days = int((mat.max(axis=1) >= total_beds).sum())
        out.append(f"**{len(bed) / len(df):.0%}** of visits used a bed, for about "
                   f"**{bed['Bed_Duration'].mean():.0f} minutes** on average. At most **{peak}** beds were in use "
                   f"at once (clinic capacity set to {total_beds}); capacity was reached on {full_days} day(s).")

    al = complaint_alerts(df, scope)
    if len(al):
        a = al.sort_values("Times normal", ascending=False).iloc[0]
        out.append(f"Biggest unusual rise: **{a['Complaint']}** in **{a['Month_Label']}** "
                   f"({a['Times normal']}x its normal level).")
    return out


def build_report_markdown(df, scope, total_beds, title, period_text):
    """Assemble a downloadable Markdown report."""
    lines = [f"# {title}", f"*Period: {period_text}*", "", "## Key figures",
             f"- Total visits: {len(df):,}", f"- Open days: {open_days(scope)}",
             f"- Patients (types): " + ", ".join(f"{k}: {v:,}" for k, v in df['Patient_Category'].value_counts().items()),
             "", "## Key insights"]
    lines += [f"- {i}".replace("**", "") for i in build_insights(df, scope, total_beds)]
    lines += ["", "## Top complaints", "| Complaint | Visits | Share |", "|---|---|---|"]
    vc = df["Health_Complaint"].value_counts()
    for c, n in vc.items():
        lines.append(f"| {c} | {n} | {n / len(df):.1%} |")
    lines += ["", "## Monthly summary", "| Month | Visits | Open days | Visits per open day |", "|---|---|---|---|"]
    for _, r in monthly_summary(df, scope).iterrows():
        lines.append(f"| {r['Month_Label']} | {r['Visits']} | {int(r['Open days'])} | {r['Visits per open day']} |")
    lines += ["", "## Hourly load", "| Time slot | Visits per open day | Load |", "|---|---|---|"]
    for _, r in hourly_load(df, scope).iterrows():
        lines.append(f"| {r['Time slot']} | {r['Average visits per open day']} | {r['Load level']} |")
    lines += ["", "*Descriptive analysis only. Not for diagnosis or treatment decisions.*"]
    return "\n".join(lines)


# ============================================================================
# 3. UI THEME
# ============================================================================

LIGHT = dict(
    bg="#F4F6FB", card="#FFFFFF", sidebar="#FFFFFF", text="#0F172A", muted="#64748B",
    border="#E2E8F0", input="#F8FAFC", hover="#F1F5F9", accent="#4F46E5", accent2="#06B6D4",
    accent_soft="rgba(79,70,229,.10)", shadow="0 1px 3px rgba(15,23,42,.07)",
    shadow_lg="0 12px 30px rgba(79,70,229,.16)", th="#F8FAFC", grid="rgba(100,116,139,.18)",
    hero="linear-gradient(135deg,#4F46E5 0%,#7C3AED 48%,#06B6D4 100%)",
    heat=["#EEF2FF", "#A5B4FC", "#6366F1", "#3730A3"],
    gauge=["rgba(16,185,129,.28)", "rgba(245,158,11,.30)", "rgba(239,68,68,.30)"],
)
DARK = dict(
    bg="#0A0F1E", card="#121A2F", sidebar="#0D1326", text="#E6EAF5", muted="#93A0BD",
    border="#222E4A", input="#0E1630", hover="#18223D", accent="#818CF8", accent2="#22D3EE",
    accent_soft="rgba(129,140,248,.16)", shadow="0 1px 3px rgba(0,0,0,.45)",
    shadow_lg="0 14px 36px rgba(0,0,0,.55)", th="#0E1630", grid="rgba(148,163,184,.14)",
    hero="linear-gradient(135deg,#312E81 0%,#5B21B6 48%,#0E7490 100%)",
    heat=["#1E1B4B", "#4338CA", "#818CF8", "#E0E7FF"],
    gauge=["rgba(16,185,129,.30)", "rgba(245,158,11,.32)", "rgba(239,68,68,.34)"],
)
PALETTE = ["#6366F1", "#14B8A6", "#F59E0B", "#F43F5E", "#8B5CF6", "#06B6D4", "#84CC16", "#EC4899"]


def theme(is_dark: bool) -> dict:
    return DARK if is_dark else LIGHT


_STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
@keyframes fadeUp { from {opacity:0; transform:translateY(10px);} to {opacity:1; transform:translateY(0);} }

html, body, .stApp { font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }
.stApp { background: var(--bg); color: var(--text); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], #MainMenu, footer { display: none !important; }
[data-testid="stHeader"] svg, [data-testid="stSidebarCollapsedControl"] svg,
[data-testid="collapsedControl"] svg, [data-testid="stSidebarCollapseButton"] svg { fill: var(--text); color: var(--text); }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1400px; }

.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] { color: var(--text); }
.stApp h3 { font-weight: 700; letter-spacing: -.01em; margin-top: .6rem; }
[data-testid="stCaptionContainer"], .stApp small { color: var(--muted) !important; }
hr { border-color: var(--border) !important; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {
  background: var(--sidebar); border-right: 1px solid var(--border); }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: var(--text); }
[data-testid="stSidebar"] h3 { font-size: .78rem; text-transform: uppercase; letter-spacing: .09em; color: var(--muted); }
[data-testid="stSidebar"] [role="radiogroup"] { gap: .12rem; }
[data-testid="stSidebar"] [role="radiogroup"] > label { width: 100%; padding: .5rem .75rem; border-radius: 11px;
  border: 1px solid transparent; transition: all .15s ease; cursor: pointer; }
[data-testid="stSidebar"] [role="radiogroup"] > label:hover { background: var(--hover); }
[data-testid="stSidebar"] [role="radiogroup"] > label > div:first-child { display: none; }
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
  background: var(--accent-soft); border-color: var(--accent); }
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) p { color: var(--accent) !important; font-weight: 700; }

.brand { display: flex; align-items: center; gap: .75rem; padding: .3rem .2rem 1rem; }
.brand-logo { width: 44px; height: 44px; border-radius: 14px; display: grid; place-items: center; font-size: 1.4rem;
  background: linear-gradient(135deg, var(--accent), var(--accent2)); box-shadow: var(--shadow-lg); }
.brand-title { font-weight: 800; font-size: 1.15rem; letter-spacing: -.02em; color: var(--text); line-height: 1.1; }
.brand-sub { font-size: .72rem; color: var(--muted); }

/* ---------- hero ---------- */
.hero { background: var(--hero); border-radius: 22px; padding: 1.5rem 1.8rem; margin-bottom: 1.2rem;
  position: relative; overflow: hidden; box-shadow: var(--shadow-lg); animation: fadeUp .45s ease both; }
.hero::after { content: ""; position: absolute; right: -70px; top: -80px; width: 300px; height: 300px;
  background: radial-gradient(circle, rgba(255,255,255,.25), transparent 65%); }
.hero::before { content: ""; position: absolute; left: 35%; bottom: -120px; width: 260px; height: 260px;
  background: radial-gradient(circle, rgba(255,255,255,.10), transparent 65%); }
.hero-row { display: flex; align-items: center; gap: 1rem; position: relative; z-index: 1; }
.hero-ico { width: 56px; height: 56px; border-radius: 16px; display: grid; place-items: center; font-size: 1.7rem;
  background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.3); }
.hero-title { color: #fff; font-size: 1.9rem; font-weight: 800; letter-spacing: -.025em; line-height: 1.15; }
.hero-sub { color: rgba(255,255,255,.86); font-size: .95rem; margin-top: .15rem; }
.chips { margin-top: 1rem; position: relative; z-index: 1; }
.chip { display: inline-block; color: #fff; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
  padding: .22rem .75rem; border-radius: 999px; font-size: .78rem; margin: 0 .4rem .3rem 0; backdrop-filter: blur(6px); }

/* ---------- metric cards ---------- */
[data-testid="stMetric"] { background: var(--card); border: 1px solid var(--border); border-radius: 16px;
  padding: 1rem 1.1rem 1rem 1.3rem; box-shadow: var(--shadow); position: relative; overflow: hidden;
  transition: transform .18s ease, box-shadow .18s ease; animation: fadeUp .45s ease both; }
[data-testid="stMetric"]::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px;
  background: linear-gradient(180deg, var(--accent), var(--accent2)); }
[data-testid="stMetric"]:hover { transform: translateY(-3px); box-shadow: var(--shadow-lg); }
[data-testid="stMetricLabel"] p { color: var(--muted) !important; font-size: .74rem; font-weight: 600;
  text-transform: uppercase; letter-spacing: .07em; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div { color: var(--text); font-weight: 800; letter-spacing: -.02em; }

/* ---------- chart + table cards ---------- */
[data-testid="stPlotlyChart"] { background: var(--card); border: 1px solid var(--border); border-radius: 18px;
  padding: .5rem; box-shadow: var(--shadow); animation: fadeUp .5s ease both; }
.tblwrap { overflow: auto; max-height: 470px; border: 1px solid var(--border); border-radius: 16px;
  background: var(--card); box-shadow: var(--shadow); margin: .3rem 0 .8rem; }
table.tbl { border-collapse: collapse; width: 100%; font-size: .85rem; }
.tbl th { position: sticky; top: 0; background: var(--th); color: var(--muted) !important; text-align: left !important;
  text-transform: uppercase; font-size: .7rem; letter-spacing: .07em; padding: .65rem .85rem; border-bottom: 1px solid var(--border); }
.tbl td { padding: .55rem .85rem; border-bottom: 1px solid var(--border); color: var(--text); }
.tbl tr:last-child td { border-bottom: none; }
.tbl tbody tr:hover td { background: var(--hover); }
.tblnote { font-size: .75rem; color: var(--muted); padding: .4rem .85rem .6rem; }

/* ---------- tabs ---------- */
.stTabs [data-baseweb="tab-list"] { gap: .3rem; background: var(--card); border: 1px solid var(--border);
  padding: .3rem; border-radius: 14px; width: fit-content; max-width: 100%; margin-bottom: .6rem; box-shadow: var(--shadow); }
.stTabs [data-baseweb="tab"] { height: auto; padding: .45rem 1rem; border-radius: 10px; background: transparent; }
.stTabs [data-baseweb="tab"] p { color: var(--muted); font-weight: 600; font-size: .88rem; }
.stTabs [data-baseweb="tab"]:hover { background: var(--hover); }
.stTabs [aria-selected="true"] { background: linear-gradient(135deg, var(--accent), var(--accent2)) !important; }
.stTabs [aria-selected="true"] p { color: #fff !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* ---------- inputs ---------- */
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"],
.stTextInput input, .stNumberInput input, .stDateInput input, .stTimeInput input, textarea {
  background: var(--input) !important; color: var(--text) !important; border-color: var(--border) !important;
  border-radius: 10px !important; }
[data-baseweb="select"] *, [data-baseweb="input"] input { color: var(--text) !important; }
[data-baseweb="select"] svg, .stNumberInput button svg { fill: var(--muted); }
.stNumberInput button { background: var(--input) !important; border-color: var(--border) !important; color: var(--text); }
[data-baseweb="tag"] { background: var(--accent-soft) !important; border-radius: 8px !important; }
[data-baseweb="tag"] span { color: var(--accent) !important; font-weight: 600; }
[data-baseweb="popover"] > div, [data-baseweb="menu"], ul[role="listbox"], [data-baseweb="calendar"] {
  background: var(--card) !important; color: var(--text) !important; border: 1px solid var(--border);
  border-radius: 12px !important; box-shadow: var(--shadow-lg); }
[data-baseweb="popover"] li, [data-baseweb="menu"] li { background: transparent !important; color: var(--text) !important; }
[data-baseweb="popover"] li:hover, [data-baseweb="menu"] li:hover { background: var(--hover) !important; }
[data-baseweb="calendar"] * { color: var(--text); }
[data-baseweb="calendar"] button { background: transparent; }
[data-baseweb="calendar"] [aria-selected="true"], [data-baseweb="calendar"] [aria-selected="true"] * {
  background: var(--accent) !important; color: #fff !important; }
[data-testid="stFileUploaderDropzone"] { background: var(--input); border: 1.5px dashed var(--border); border-radius: 14px; }
[data-testid="stFileUploaderDropzone"] * { color: var(--muted); }
[data-testid="stForm"] { background: var(--card); border: 1px solid var(--border); border-radius: 18px; box-shadow: var(--shadow); }
[data-testid="stExpander"] { background: var(--card); border: 1px solid var(--border) !important; border-radius: 14px; }
[data-testid="stExpander"] summary p { color: var(--text); font-weight: 600; }

/* ---------- buttons ---------- */
.stApp .stButton button, .stApp .stDownloadButton button, .stApp [data-testid="stFormSubmitButton"] button {
  background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 11px;
  font-weight: 600; transition: all .15s ease; }
.stApp .stButton button:hover, .stApp .stDownloadButton button:hover {
  border-color: var(--accent); color: var(--accent); transform: translateY(-1px); box-shadow: var(--shadow-lg); }
.stApp [data-testid="stFormSubmitButton"] button { background: linear-gradient(135deg, var(--accent), var(--accent2));
  color: #fff; border: none; }
.stApp [data-testid="stFormSubmitButton"] button:hover { color: #fff; filter: brightness(1.08); }
.stApp .stButton button p, .stApp .stDownloadButton button p { color: inherit; }
.stApp [data-testid="stFormSubmitButton"] button p { color: #fff; }

/* ---------- callouts ---------- */
.note { display: flex; gap: .65rem; align-items: flex-start; border-radius: 14px; padding: .8rem 1rem;
  margin: .4rem 0 .9rem; border: 1px solid; color: var(--text); font-size: .92rem; line-height: 1.45; }
.note.info { background: rgba(99,102,241,.12); border-color: rgba(99,102,241,.45); }
.note.ok   { background: rgba(16,185,129,.12); border-color: rgba(16,185,129,.45); }
.note.warn { background: rgba(245,158,11,.13); border-color: rgba(245,158,11,.5); }
.note.err  { background: rgba(239,68,68,.12);  border-color: rgba(239,68,68,.5); }

/* ---------- insight + alert cards ---------- */
.card-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: .8rem; margin: .4rem 0 1rem; }
.insight { display: flex; gap: .75rem; background: var(--card); border: 1px solid var(--border); border-radius: 16px;
  padding: .9rem 1rem; box-shadow: var(--shadow); animation: fadeUp .5s ease both; transition: transform .18s ease; }
.insight:hover { transform: translateY(-2px); }
.insight .ico { flex: 0 0 38px; height: 38px; border-radius: 12px; display: grid; place-items: center;
  background: var(--accent-soft); font-size: 1.1rem; }
.insight .txt { color: var(--text); font-size: .9rem; line-height: 1.5; }
.insight b { color: var(--accent); }
.pill { display: inline-block; padding: .12rem .6rem; border-radius: 999px; font-size: .74rem; font-weight: 700; }
.pill.high { background: rgba(239,68,68,.18); color: #EF4444; }
.pill.mid  { background: rgba(245,158,11,.20); color: #D97706; }
.pill.low  { background: rgba(16,185,129,.18); color: #10B981; }

/* ---------- progress, beds, hour strip ---------- */
.pwrap { margin: .3rem 0 1rem; }
.plabel { display: flex; justify-content: space-between; font-size: .85rem; color: var(--muted); margin-bottom: .35rem; }
.plabel b { color: var(--text); }
.pbar { height: 14px; border-radius: 999px; background: var(--border); overflow: hidden; }
.pbar > div { height: 100%; border-radius: 999px; transition: width .6s ease; }
.bedgrid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: .8rem; margin: .4rem 0 1rem; }
.bed { border-radius: 16px; padding: .95rem .8rem; text-align: center; border: 1px solid var(--border);
  background: var(--card); box-shadow: var(--shadow); animation: fadeUp .5s ease both; }
.bed.free { border-color: rgba(16,185,129,.55); background: linear-gradient(180deg, rgba(16,185,129,.14), var(--card)); }
.bed.busy { border-color: rgba(239,68,68,.6); background: linear-gradient(180deg, rgba(239,68,68,.16), var(--card)); }
.bed .b-ico { font-size: 1.9rem; line-height: 1.2; }
.bed .b-title { font-weight: 700; color: var(--text); margin-top: .15rem; }
.bed .b-sub { font-size: .76rem; color: var(--muted); margin-top: .1rem; }
.hourstrip { display: grid; grid-template-columns: repeat(auto-fit, minmax(92px, 1fr)); gap: .5rem; margin: .3rem 0 1rem; }
.hour { border-radius: 14px; padding: .65rem .4rem; text-align: center; border: 1px solid var(--border);
  background: var(--card); animation: fadeUp .5s ease both; }
.hour .t { font-size: .74rem; color: var(--muted); }
.hour .v { font-size: 1.25rem; font-weight: 800; color: var(--text); }
.hour .l { font-size: .68rem; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; }
.hour.High { background: rgba(239,68,68,.15); border-color: rgba(239,68,68,.5); } .hour.High .l { color: #EF4444; }
.hour.Moderate { background: rgba(245,158,11,.14); border-color: rgba(245,158,11,.5); } .hour.Moderate .l { color: #D97706; }
.hour.Low { background: rgba(16,185,129,.13); border-color: rgba(16,185,129,.5); } .hour.Low .l { color: #10B981; }

::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 10px; }
"""


def build_css(t: dict) -> str:
    """Global stylesheet for the chosen palette."""
    root = (":root{" + "".join([
        f"--bg:{t['bg']};--card:{t['card']};--sidebar:{t['sidebar']};--text:{t['text']};--muted:{t['muted']};",
        f"--border:{t['border']};--input:{t['input']};--hover:{t['hover']};--accent:{t['accent']};",
        f"--accent2:{t['accent2']};--accent-soft:{t['accent_soft']};--shadow:{t['shadow']};",
        f"--shadow-lg:{t['shadow_lg']};--th:{t['th']};--hero:{t['hero']};"]) + "}")
    return root + _STATIC_CSS


# ---------------------------------------------------------------- html builders
def _bold(text: str) -> str:
    """Escape text, then turn **x** into <b>x</b>."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(str(text)))


def hero_html(icon, title, subtitle, chips=()):
    chip_html = "".join(f'<span class="chip">{html.escape(c)}</span>' for c in chips)
    return (f'<div class="hero"><div class="hero-row"><div class="hero-ico">{icon}</div><div>'
            f'<div class="hero-title">{html.escape(title)}</div><div class="hero-sub">{html.escape(subtitle)}</div>'
            f'</div></div><div class="chips">{chip_html}</div></div>')


def note_html(kind, text):
    icon = {"info": "ℹ️", "ok": "✅", "warn": "⚠️", "err": "⛔"}[kind]
    return f'<div class="note {kind}"><div>{icon}</div><div>{_bold(text)}</div></div>'


def _icon_for(text):
    s = text.lower()
    for key, ico in [("unusual", "⚠️"), ("bed", "🛏️"), ("latest 4 weeks", "📈"), ("weekday", "🗓️"),
                     ("age group", "👥"), ("hour", "⏰"), ("month", "📅"), ("complaint", "🩺")]:
        if key in s:
            return ico
    return "📊"


def insight_cards_html(lines):
    cards = "".join(f'<div class="insight"><div class="ico">{_icon_for(x)}</div><div class="txt">{_bold(x)}</div></div>'
                    for x in lines)
    return f'<div class="card-grid">{cards}</div>'


def alert_cards_html(rows):
    """rows: list of dicts with Complaint, Month_Label, Times normal, Visits per open day, Normal level."""
    cards = []
    for r in rows:
        x = r["Times normal"]
        cls, word = ("high", "Strong rise") if x >= 2 else (("mid", "Clear rise") if x >= 1.5 else ("low", "Mild rise"))
        cards.append(
            f'<div class="insight"><div class="ico">⚠️</div><div class="txt"><b>{html.escape(str(r["Complaint"]))}</b>'
            f' in {html.escape(str(r["Month_Label"]))}<br><span class="pill {cls}">{word}: {x}x normal</span><br>'
            f'{r["Visits per open day"]} visits per open day vs usual {r["Normal level"]}</div></div>')
    return f'<div class="card-grid">{"".join(cards)}</div>'


def progress_html(pct, label_left, label_right=""):
    pct = max(0, min(100, pct))
    color = "#10B981" if pct < 50 else ("#F59E0B" if pct < 80 else "#EF4444")
    return (f'<div class="pwrap"><div class="plabel"><span>{html.escape(label_left)}</span><b>{html.escape(label_right)}</b>'
            f'</div><div class="pbar"><div style="width:{pct:.0f}%;background:{color}"></div></div></div>')


def bed_map_html(busy, total, now):
    """busy: list of (complaint, free_at_datetime)."""
    tiles = []
    for i in range(total):
        if i < len(busy):
            comp, end = busy[i]
            tiles.append(f'<div class="bed busy"><div class="b-ico">🛏️</div><div class="b-title">Bed {i + 1}</div>'
                         f'<div class="b-sub">In use: {html.escape(str(comp))}<br>Free at {end:%H:%M}</div></div>')
        else:
            tiles.append(f'<div class="bed free"><div class="b-ico">🛏️</div><div class="b-title">Bed {i + 1}</div>'
                         f'<div class="b-sub">Available</div></div>')
    return f'<div class="bedgrid">{"".join(tiles)}</div>'


def hour_strip_html(rows):
    """rows: list of dicts with 'Time slot', 'Average visits per open day', 'Load level'."""
    tiles = "".join(
        f'<div class="hour {r["Load level"]}"><div class="t">{r["Time slot"][:5]}</div>'
        f'<div class="v">{r["Average visits per open day"]}</div><div class="l">{r["Load level"]}</div></div>'
        for r in rows)
    return f'<div class="hourstrip">{tiles}</div>'


def brand_html():
    return ('<div class="brand"><div class="brand-logo">🏥</div><div><div class="brand-title">CampusCare</div>'
            '<div class="brand-sub">CHRIST University · Clinic Analytics</div></div></div>')


# ============================================================================
# 4. APP
# ============================================================================

st.set_page_config(page_title="CampusCare | Clinic Analytics", page_icon="🏥", layout="wide")

# ---- theme (dark mode is stored in session state; the sidebar toggle below changes it)
if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = True
IS_DARK = bool(st.session_state["dark_mode"])
T = theme(IS_DARK)
st.markdown(f"<style>{build_css(T)}</style>", unsafe_allow_html=True)

DATA_PATH = os.path.join("data", "clinic_visits.csv")
ORIGINAL_PATH = os.path.join("data", "clinic_visits_original.csv")
BACKUP_DIR = os.path.join("data", "backups")


# ================================================================ file helpers
def load_raw() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        os.makedirs("data", exist_ok=True)
        pd.DataFrame(columns=BASE_COLS).to_csv(DATA_PATH, index=False)
    raw = pd.read_csv(DATA_PATH, dtype=str)
    for c in BASE_COLS:
        if c not in raw.columns:
            raw[c] = np.nan
    return raw[BASE_COLS]


def save_raw(raw: pd.DataFrame):
    raw[BASE_COLS].to_csv(DATA_PATH, index=False)


def next_visit_id(raw: pd.DataFrame) -> str:
    nums = pd.to_numeric(raw["Visit_ID"].astype(str).str[1:], errors="coerce")
    return f"V{(int(nums.max()) if nums.notna().any() else 0) + 1:05d}"


def complaint_options(raw: pd.DataFrame):
    return sorted(set(KNOWN_COMPLAINTS) | set(raw["Health_Complaint"].dropna().astype(str)))


def style_fig(fig):
    """Apply the active light/dark look to any Plotly figure."""
    fig.update_layout(
        template="plotly_dark" if IS_DARK else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=T["text"]),
        colorway=PALETTE, margin=dict(l=24, r=24, t=64, b=24),
        title=dict(font=dict(size=16), x=0.02),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=T["card"], font_color=T["text"], bordercolor=T["border"]))
    fig.update_xaxes(gridcolor=T["grid"], zeroline=False, linecolor=T["border"])
    fig.update_yaxes(gridcolor=T["grid"], zeroline=False, linecolor=T["border"])
    try:
        fig.update_traces(marker_cornerradius=6, selector=dict(type="bar"))
    except Exception:
        pass
    return fig


def show(fig, height=None):
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(style_fig(fig), config={"displayModeBar": False})


def hero(icon, title, subtitle, chips=()):
    st.markdown(hero_html(icon, title, subtitle, chips), unsafe_allow_html=True)


def note(kind, text):
    st.markdown(note_html(kind, text), unsafe_allow_html=True)


def table(df, hide_index=False, max_rows=200):
    """Theme-aware HTML table (works in both light and dark mode)."""
    if df is None or len(df) == 0:
        note("info", "Nothing to show.")
        return
    d = df.head(max_rows)
    out = d.to_html(index=not hide_index, border=0, classes="tbl", na_rep="-", escape=True,
                    float_format=lambda x: f"{x:,.2f}".rstrip("0").rstrip("."))
    out = "".join(line.strip() for line in out.splitlines())  # no blank lines, so Markdown keeps it as one block
    extra = (f'<div class="tblnote">Showing the first {max_rows:,} of {len(df):,} rows. '
             f'Use the download button for everything.</div>') if len(df) > max_rows else ""
    st.markdown(f'<div class="tblwrap">{out}{extra}</div>', unsafe_allow_html=True)


def insight_cards(lines):
    st.markdown(insight_cards_html(lines), unsafe_allow_html=True)


def alert_cards(al, limit=12):
    rows = al.sort_values("Times normal", ascending=False).head(limit).to_dict("records")
    st.markdown(alert_cards_html(rows), unsafe_allow_html=True)


def raw_now_count():
    return load_raw()


def flash_message():
    if "flash" in st.session_state:
        note("ok", st.session_state.pop("flash"))


def validate_visit(complaint, bed_used, duration, when):
    errors = []
    if not complaint:
        errors.append("Please choose or type a complaint.")
    if bed_used and duration <= 0:
        errors.append("A bed was used, so enter a duration above 0 minutes.")
    if not bed_used and duration > 0:
        errors.append("A duration was entered but 'Bed used' is not ticked.")
    if when > datetime.now():
        errors.append("The visit date and time cannot be in the future.")
    return errors


# ================================================================ load data
raw = load_raw()
all_df, load_issues = clean_and_prepare(raw)

st.sidebar.markdown(brand_html(), unsafe_allow_html=True)
st.sidebar.toggle(f"{'🌙' if IS_DARK else '☀️'} Dark mode", key="dark_mode")
PAGE_DEFS = [("🏠", "Dashboard Overview"), ("🧑‍⚕️", "Patient Management"), ("👥", "Patient Analytics"),
             ("🩺", "Health Complaint Analysis"), ("🌦️", "Seasonal Illness Monitoring"),
             ("📈", "Visit Trend Analysis"), ("⏰", "Peak Hour Analysis"), ("🛏️", "Bed Usage Monitoring"),
             ("📝", "Reports and Insights"), ("🗂️", "Data Management")]
LABELS = {f"{i}  {n}": n for i, n in PAGE_DEFS}
page = LABELS[st.sidebar.radio("Navigate", list(LABELS), label_visibility="collapsed")]

# ---- global filters
st.sidebar.divider()
st.sidebar.subheader("Filters")
if all_df.empty:
    scope, fdf = all_df, all_df
    d1 = d2 = date.today()
    TOTAL_BEDS = 4
    NOW = pd.Timestamp(datetime.now())
else:
    dmin, dmax = all_df["Date"].min().date(), all_df["Date"].max().date()
    picked = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
    d1, d2 = (picked if isinstance(picked, (tuple, list)) and len(picked) == 2 else (dmin, dmax))
    types = st.sidebar.multiselect("Patient type", PATIENT_TYPES, default=PATIENT_TYPES)
    scope = all_df[(all_df["Date"].dt.date >= d1) & (all_df["Date"].dt.date <= d2)]
    fdf = scope[scope["Patient_Category"].isin(types)] if types else scope.iloc[0:0]

    st.sidebar.subheader("Settings")
    TOTAL_BEDS = st.sidebar.number_input("Total clinic beds", 1, 20, 4)
    clock = st.sidebar.radio("Reference time for 'now'", ["Latest record in data", "System clock"],
                             help="The sample data is historical, so 'Latest record' treats the newest "
                                  "entry as the present moment.")
    NOW = all_df["Visit_Start"].max() if clock.startswith("Latest") else pd.Timestamp(datetime.now())
    st.sidebar.caption(f"Showing {len(fdf):,} of {len(all_df):,} records")
if st.sidebar.button("🔄 Refresh"):
    st.rerun()
st.sidebar.caption("Descriptive analytics only. No names or personal identifiers are stored.")

NEEDS_DATA = page not in ("Patient Management", "Data Management")
if NEEDS_DATA and all_df.empty:
    note("warn", "There are no valid visit records yet. Add one in Patient Management or import data in "
                 "Data Management.")
    st.stop()
if NEEDS_DATA and fdf.empty:
    note("warn", "No records match the current filters. Widen the date range or patient type in the sidebar.")
    st.stop()


# ================================================================ 1. OVERVIEW
def page_overview():
    hero("🏠", "Dashboard Overview", "A live snapshot of clinic activity, bed availability and the patterns behind it",
         [f"🟢 Live as of {NOW:%d %b %Y, %H:%M}", f"{len(fdf):,} visits in view", f"{d1:%d %b %Y} to {d2:%d %b %Y}"])
    today = NOW.normalize()
    today_n = int((all_df["Date"] == today).sum())
    month_n = int((all_df["Month"] == today.strftime("%Y-%m")).sum())
    occ, avail, pct, _ = bed_status(all_df, NOW, TOTAL_BEDS)

    st.subheader("Right now")
    a, b, c, d = st.columns(4)
    a.metric("Visits today", today_n)
    b.metric(f"Visits in {today:%b %Y}", month_n)
    c.metric("Beds available", f"{avail} of {TOTAL_BEDS}")
    d.metric("Bed occupancy", f"{pct:.0f}%")

    st.subheader("Selected period")
    top = fdf["Health_Complaint"].value_counts()
    hr = fdf.groupby("Hour").size()
    a, b, c, d = st.columns(4)
    a.metric("Total visits", f"{len(fdf):,}")
    b.metric("Average per open day", f"{len(fdf) / open_days(scope):.1f}")
    c.metric("Most common complaint", top.index[0], f"{top.iloc[0] / len(fdf):.0%} of visits", delta_color="off")
    d.metric("Busiest hour", f"{int(hr.idxmax()):02d}:00", f"{int(hr.max())} visits", delta_color="off")

    left, right = st.columns(2)
    with left:
        mix = fdf["Patient_Category"].value_counts().reset_index()
        mix.columns = ["Patient type", "Visits"]
        fig = px.pie(mix, names="Patient type", values="Visits", hole=0.5, title="Who visits the clinic")
        show(fig)
    with right:
        ms = monthly_summary(fdf, scope)
        fig = px.line(ms, x="Month_Label", y="Visits", markers=True, title="Monthly visits")
        fig.update_xaxes(title="")
        show(fig)

    left, right = st.columns([1, 2])
    with left:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=pct, number={"suffix": "%"},
            title={"text": "Bed occupancy"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": T["accent"]},
                   "steps": [{"range": [0, 50], "color": T["gauge"][0]},
                             {"range": [50, 80], "color": T["gauge"][1]},
                             {"range": [80, 100], "color": T["gauge"][2]}]}))
        show(gauge, 300)
    with right:
        st.subheader("Key insights")
        insight_cards(build_insights(fdf, scope, TOTAL_BEDS)[:4])

    st.subheader("Most recent visits")
    cols = ["Visit_ID", "Visit_Date", "Visit_Time", "Patient_Category", "Age", "Health_Complaint", "Bed_Used"]
    table(all_df.sort_values("Visit_Start", ascending=False).head(10)[cols], hide_index=True)


# ================================================================ 2. PATIENT MANAGEMENT
def page_patient_management():
    hero("🧑‍⚕️", "Patient Management", "Register, find, correct and remove visit records",
         ["🔒 No names or identifiers collected", f"{len(all_df):,} records on file"])
    flash_message()
    tab_add, tab_find, tab_edit = st.tabs(["➕ Register a visit", "🔍 Search records", "✏️ Edit or delete"])
    raw_now = load_raw()
    options = complaint_options(raw_now)

    with tab_add:
        with st.form("add_visit", clear_on_submit=True):
            c1, c2 = st.columns(2)
            v_date = c1.date_input("Visit date", value=date.today(), max_value=date.today())
            v_time = c2.time_input("Visit time", value=datetime.now().time().replace(second=0, microsecond=0))
            c1, c2 = st.columns(2)
            v_type = c1.selectbox("Patient type", PATIENT_TYPES)
            v_age = c2.number_input("Age", 15, 80, 20)
            c1, c2 = st.columns(2)
            v_comp = c1.selectbox("Health complaint", options + ["Other (type below)"])
            v_other = c2.text_input("If other, type the complaint")
            c1, c2 = st.columns(2)
            v_bed = c1.checkbox("Clinic bed used")
            v_dur = c2.number_input("Bed duration (minutes)", 0, 480, 0, step=5)
            submitted = st.form_submit_button("Save visit")
        if submitted:
            complaint = v_other.strip().title() if v_comp.startswith("Other") else v_comp
            errors = validate_visit(complaint, v_bed, v_dur, datetime.combine(v_date, v_time))
            same = raw_now[(raw_now["Visit_Date"] == v_date.isoformat())
                           & (raw_now["Visit_Time"] == v_time.strftime("%H:%M"))
                           & (raw_now["Health_Complaint"] == complaint)
                           & (raw_now["Age"] == str(int(v_age)))
                           & (raw_now["Patient_Category"] == v_type)]
            if len(same):
                errors.append("An identical record already exists (same date, time, type, age and complaint).")
            if errors:
                for e in errors:
                    note("err", e)
            else:
                vid = next_visit_id(raw_now)
                new = pd.DataFrame([{"Visit_ID": vid, "Visit_Date": v_date.isoformat(),
                                     "Visit_Time": v_time.strftime("%H:%M"), "Patient_Category": v_type,
                                     "Age": str(int(v_age)), "Health_Complaint": complaint,
                                     "Bed_Used": "Yes" if v_bed else "No",
                                     "Bed_Duration": str(int(v_dur)) if v_bed else "0"}])
                save_raw(pd.concat([raw_now, new], ignore_index=True))
                st.session_state["flash"] = f"Visit {vid} saved. Every dashboard page now includes it."
                st.rerun()

    with tab_find:
        if all_df.empty:
            note("info", "No records yet.")
        else:
            c1, c2, c3 = st.columns(3)
            id_q = c1.text_input("Visit ID contains")
            comp_f = c2.multiselect("Complaint", sorted(all_df["Health_Complaint"].unique()))
            type_f = c3.multiselect("Patient type", PATIENT_TYPES, default=PATIENT_TYPES, key="pm_type")
            c1, c2, c3 = st.columns(3)
            dmin_, dmax_ = all_df["Date"].min().date(), all_df["Date"].max().date()
            rng = c1.date_input("Date range", (dmin_, dmax_), min_value=dmin_, max_value=dmax_, key="pm_dates")
            ages = c2.slider("Age range", 15, 80, (15, 80))
            bed_f = c3.selectbox("Bed use", ["Any", "Bed used", "No bed"])
            v = all_df[all_df["Patient_Category"].isin(type_f) & all_df["Age"].between(*ages)]
            if isinstance(rng, (tuple, list)) and len(rng) == 2:
                v = v[(v["Date"].dt.date >= rng[0]) & (v["Date"].dt.date <= rng[1])]
            if id_q:
                v = v[v["Visit_ID"].str.contains(id_q.strip(), case=False)]
            if comp_f:
                v = v[v["Health_Complaint"].isin(comp_f)]
            if bed_f != "Any":
                v = v[v["Bed_Used"] == ("Yes" if bed_f == "Bed used" else "No")]
            st.write(f"**{len(v):,}** records match")
            shown = v.sort_values("Visit_Start", ascending=False)[BASE_COLS]
            table(shown, hide_index=True)
            st.download_button("⬇️ Download these records (CSV)", shown.to_csv(index=False),
                               "visit_records.csv", "text/csv")

    with tab_edit:
        if raw_now.empty:
            note("info", "No records yet.")
        else:
            vid = st.text_input("Enter a Visit ID (for example V00010)").strip().upper()
            if vid:
                idx = raw_now.index[raw_now["Visit_ID"] == vid]
                if len(idx) == 0:
                    note("warn", "No visit with that ID.")
                else:
                    i = idx[0]
                    rec = raw_now.loc[i]
                    st.write("Current record:")
                    table(rec.to_frame().T, hide_index=True)
                    with st.form("edit_visit"):
                        c1, c2 = st.columns(2)
                        e_date = c1.date_input("Visit date", value=pd.to_datetime(rec["Visit_Date"]).date(),
                                               max_value=date.today())
                        e_time = c2.time_input("Visit time",
                                               value=datetime.strptime(str(rec["Visit_Time"])[:5], "%H:%M").time())
                        c1, c2 = st.columns(2)
                        e_type = c1.selectbox("Patient type", PATIENT_TYPES,
                                              index=PATIENT_TYPES.index(rec["Patient_Category"])
                                              if rec["Patient_Category"] in PATIENT_TYPES else 0)
                        e_age = c2.number_input("Age", 15, 80, int(float(rec["Age"])))
                        c1, c2 = st.columns(2)
                        e_comp = c1.selectbox("Health complaint", options,
                                              index=options.index(rec["Health_Complaint"])
                                              if rec["Health_Complaint"] in options else 0)
                        e_bed = c2.checkbox("Clinic bed used", value=(rec["Bed_Used"] == "Yes"))
                        e_dur = st.number_input("Bed duration (minutes)", 0, 480,
                                                int(pd.to_numeric(rec["Bed_Duration"], errors="coerce") if pd.notna(rec["Bed_Duration"]) else 0), step=5)
                        save_btn = st.form_submit_button("Save changes")
                    if save_btn:
                        errs = validate_visit(e_comp, e_bed, e_dur, datetime.combine(e_date, e_time))
                        if errs:
                            for e in errs:
                                note("err", e)
                        else:
                            raw_now.loc[i] = [vid, e_date.isoformat(), e_time.strftime("%H:%M"), e_type,
                                              str(int(e_age)), e_comp, "Yes" if e_bed else "No",
                                              str(int(e_dur)) if e_bed else "0"]
                            save_raw(raw_now)
                            st.session_state["flash"] = f"Visit {vid} updated."
                            st.rerun()
                    st.divider()
                    sure = st.checkbox(f"I want to permanently delete {vid}")
                    if st.button("🗑️ Delete this visit", disabled=not sure):
                        save_raw(raw_now.drop(index=i))
                        st.session_state["flash"] = f"Visit {vid} deleted."
                        st.rerun()


# ================================================================ 3. PATIENT ANALYTICS
def page_patient_analytics():
    hero("👥", "Patient Analytics", "Who uses the clinic, and which age groups come for which complaints",
         [f"{len(fdf):,} visits in view", f"{d1:%d %b %Y} to {d2:%d %b %Y}"])
    avg_age = fdf["Age"].mean()
    a, b, c = st.columns(3)
    a.metric("Visits", f"{len(fdf):,}")
    b.metric("Average age", f"{avg_age:.1f}")
    c.metric("Largest age group", fdf["Age_Group"].value_counts().index[0])
    t1, t2, t3 = st.tabs(["Visitor profile", "Age and complaints", "Patient type profile"])

    with t1:
        l, r = st.columns(2)
        with l:
            mix = fdf["Patient_Category"].value_counts().reset_index()
            mix.columns = ["Patient type", "Visits"]
            show(px.pie(mix, names="Patient type", values="Visits", hole=0.45, title="Patient mix"))
        with r:
            show(px.histogram(fdf, x="Age", nbins=25, title="Age distribution"))
        ag = fdf["Age_Group"].value_counts().reindex(AGE_LABELS, fill_value=0).reset_index()
        ag.columns = ["Age group", "Visits"]
        show(px.bar(ag, x="Age group", y="Visits", text="Visits", title="Visits by age group"))

    with t2:
        pv = pd.crosstab(fdf["Age_Group"], fdf["Health_Complaint"]).reindex(AGE_LABELS, fill_value=0)
        share = pv.div(pv.sum(axis=1).replace(0, np.nan), axis=0).mul(100).round(1)
        fig = px.imshow(share, text_auto=True, aspect="auto", color_continuous_scale=T["heat"],
                        labels={"color": "% of age group"},
                        title="Complaint mix within each age group (% of that age group's visits)")
        show(fig)
        ac = fdf.groupby("Health_Complaint")["Age"].mean().round(1).sort_values().reset_index()
        ac.columns = ["Complaint", "Average age"]
        show(px.bar(ac, x="Average age", y="Complaint", orientation="h", text="Average age",
                    title="Average age by complaint"))

    with t3:
        st.caption("What each patient type most often visits for (percent of that type's own visits).")
        pt = pd.crosstab(fdf["Health_Complaint"], fdf["Patient_Category"], normalize="columns").mul(100).round(1)
        pt = pt.reset_index().melt("Health_Complaint", var_name="Patient type", value_name="Share of visits (%)")
        show(px.bar(pt, x="Share of visits (%)", y="Health_Complaint", color="Patient type",
                    orientation="h", barmode="group", title="Complaint profile by patient type"))
        c1, c2 = st.columns(2)
        with c1:
            ap = fdf.groupby("Patient_Category")["Age"].describe()[["count", "mean", "min", "max"]].round(1)
            table(ap)
        with c2:
            per = pd.crosstab(fdf["Patient_Category"], fdf["Period"])[
                [p for p in PERIOD_ORDER if p in fdf["Period"].unique()]]
            table(per)


# ================================================================ 4. COMPLAINTS
def page_complaints():
    hero("🩺", "Health Complaint Analysis", "What people visit for, and which complaints are rising or falling",
         [f"{fdf['Health_Complaint'].nunique()} complaint types", f"{len(fdf):,} visits in view"])
    vc = fdf["Health_Complaint"].value_counts().reset_index()
    vc.columns = ["Complaint", "Visits"]
    vc["Share (%)"] = (vc["Visits"] / vc["Visits"].sum() * 100).round(1)

    st.subheader("Top 5 complaints")
    cols = st.columns(5)
    for col, (_, r) in zip(cols, vc.head(5).iterrows()):
        col.metric(r["Complaint"], f"{r['Visits']:,}", f"{r['Share (%)']}% of visits", delta_color="off")

    t1, t2, t3 = st.tabs(["Overview", "Rising and falling", "By time and age"])
    with t1:
        l, r = st.columns(2)
        with l:
            show(px.bar(vc.sort_values("Visits"), x="Visits", y="Complaint", orientation="h",
                        text="Visits", title="Visits per complaint"))
        with r:
            grp = fdf["Complaint_Group"].value_counts().reset_index()
            grp.columns = ["Group", "Visits"]
            show(px.pie(grp, names="Group", values="Visits", hole=0.45, title="Complaint groups"))
        show(px.pie(vc, names="Complaint", values="Visits", title="Complaint distribution"))
        table(vc, hide_index=True)

    with t2:
        days = st.radio("Compare the last", [14, 28, 56], index=1, horizontal=True,
                        format_func=lambda x: f"{x} days vs the {x} days before")
        ch = recent_change(fdf, days)
        if ch.empty:
            note("info", "Not enough data.")
        else:
            st.caption("'Rising' or 'Falling' means a change of 15% or more. Small counts can swing a lot.")
            table(ch, hide_index=True)
            plot = ch.dropna(subset=["Change %"])
            if len(plot):
                show(px.bar(plot.sort_values("Change %"), x="Change %", y="Health_Complaint", orientation="h",
                            color="Direction", title="Change in visits"))

    with t3:
        wd = pd.crosstab(fdf["Health_Complaint"], fdf["Weekday"]).reindex(columns=[w for w in WEEKDAYS
                                                                                  if w in fdf["Weekday"].unique()])
        show(px.imshow(wd, text_auto=True, aspect="auto", color_continuous_scale=T["heat"],
                       title="Complaints by weekday (visit counts)"))
        ap = pd.crosstab(fdf["Health_Complaint"], fdf["Period"])[
            [p for p in PERIOD_ORDER if p in fdf["Period"].unique()]]
        show(px.imshow(ap, text_auto=True, aspect="auto", color_continuous_scale=T["heat"],
                       title="Complaints by time of day (visit counts)"))


# ================================================================ 5. SEASONAL
def page_seasonal():
    hero("🌦️", "Seasonal Illness Monitoring", "How reported complaints move through the months and seasons",
         ["Patterns in reported visits, not causes", f"{d1:%b %Y} to {d2:%b %Y}"])
    note("info", "These are patterns in reported clinic visits, not medical causes. Months are compared using "
            "visits per open day so shorter months are treated fairly.")
    rate = complaint_rate_by_month(fdf, scope)
    counts = fdf.groupby(["Month", "Health_Complaint"]).size().unstack(fill_value=0)
    labels = {m: pd.to_datetime(m + "-01").strftime("%b %Y") for m in rate.index}
    if len(rate) < 2:
        note("warn", "Select a date range covering at least two months for seasonal analysis.")
        return
    t1, t2, t3, t4 = st.tabs(["Monthly patterns", "Seasons", "Unusual rises", "Peak months"])

    with t1:
        focus = st.multiselect("Complaints to show", list(rate.columns),
                               default=[c for c in ["Fever", "Common Cold", "Cough"] if c in rate.columns])
        if focus:
            long = rate[focus].rename(index=labels).reset_index().melt("Month", var_name="Complaint",
                                                                       value_name="Visits per open day")
            show(px.line(long, x="Month", y="Visits per open day", color="Complaint", markers=True,
                         title="Monthly pattern of selected complaints"))
        mode = st.radio("Heatmap shows", ["Visits per open day", "Total visits"], horizontal=True)
        hm = (rate if mode.startswith("Visits per") else counts).rename(index=labels).T
        show(px.imshow(hm.round(2), text_auto=True, aspect="auto", color_continuous_scale=T["heat"],
                       title=f"Complaints across months ({mode.lower()})"))

    with t2:
        season_days = scope.groupby("Season")["Date"].nunique()
        sc = fdf.groupby(["Season", "Health_Complaint"]).size().unstack(fill_value=0)
        sr = sc.div(season_days.reindex(sc.index), axis=0).reindex(
            [s for s in SEASON_ORDER if s in sc.index]).round(2)
        long = sr.reset_index().melt("Season", var_name="Complaint", value_name="Visits per open day")
        show(px.bar(long, x="Season", y="Visits per open day", color="Complaint", barmode="group",
                    title="Complaints by season"))
        st.caption("Seasons used: Summer (Mar-May), Monsoon (Jun-Sep), Post-monsoon (Oct-Nov), Winter (Dec-Feb).")
        tot = fdf.groupby("Season").size() / season_days
        tot = tot.reindex([s for s in SEASON_ORDER if s in tot.index]).round(2).reset_index()
        tot.columns = ["Season", "Visits per open day"]
        show(px.bar(tot, x="Season", y="Visits per open day", text="Visits per open day",
                    title="Overall clinic activity by season"))

    with t3:
        sens = st.slider("Sensitivity (lower = more alerts)", 1.0, 3.0, 1.5, 0.1,
                         help="How many standard deviations above a complaint's own normal level a month "
                              "must be to count as unusual.")
        al = complaint_alerts(fdf, scope, sens)
        if al.empty:
            note("ok", "No unusual monthly rises at this sensitivity.")
        else:
            note("warn", f"{len(al)} unusual monthly rise(s) found. Showing the strongest.")
            alert_cards(al)

    with t4:
        pk = pd.DataFrame({"Peak month": rate.idxmax().map(labels),
                           "Visits per open day": rate.max().round(2),
                           "Lowest month": rate.idxmin().map(labels),
                           "Lowest visits per open day": rate.min().round(2)})
        table(pk)


# ================================================================ 6. TRENDS
def page_trends():
    hero("📈", "Visit Trend Analysis", "Daily, weekly and monthly clinic activity, unusual days and a short look ahead",
         [f"{open_days(scope)} open days in view", f"{len(fdf):,} visits"])
    t1, t2, t3, t4 = st.tabs(["Daily", "Weekly and monthly", "Month comparison", "Next 7 days (forecast)"])
    daily = daily_series(fdf, scope)

    with t1:
        fig = px.line(daily, x="Date", y="Visits", title="Daily visits")
        fig.add_scatter(x=daily["Date"], y=daily["7-day average"], mode="lines", name="7-day average")
        hi = daily[daily["Unusually high"]]
        fig.add_scatter(x=hi["Date"], y=hi["Visits"], mode="markers", name="Unusually high day",
                        marker=dict(size=9, color="red"))
        show(fig)
        c1, c2, c3 = st.columns(3)
        c1.metric("Average per open day", f"{daily['Visits'].mean():.1f}")
        c2.metric("Highest single day", int(daily["Visits"].max()))
        c3.metric("Unusually high days", int(daily["Unusually high"].sum()))
        if len(hi):
            st.caption("Unusually high = more than the average plus 2 standard deviations.")
            table(hi[["Date", "Visits"]].assign(Date=hi["Date"].dt.strftime("%a %d %b %Y")),
                         hide_index=True)

    with t2:
        wk = fdf.groupby("Week").size().reset_index(name="Visits")
        show(px.bar(wk, x="Week", y="Visits", title="Weekly visits"))
        ms = monthly_summary(fdf, scope)
        l, r = st.columns(2)
        with l:
            show(px.line(ms, x="Month_Label", y="Visits", markers=True, title="Monthly visits"))
        with r:
            show(px.bar(ms, x="Month_Label", y="Visits per open day", title="Visits per open day, by month"))
        table(ms.drop(columns="Month"), hide_index=True)

    with t3:
        ms = monthly_summary(fdf, scope)
        if len(ms) < 2:
            note("info", "Need at least two months of data.")
        else:
            cur, prev = ms.iloc[-1], ms.iloc[-2]
            ch = (cur["Visits per open day"] - prev["Visits per open day"]) / prev["Visits per open day"] * 100
            a, b, c = st.columns(3)
            a.metric(prev["Month_Label"], f"{prev['Visits per open day']} per open day")
            b.metric(cur["Month_Label"], f"{cur['Visits per open day']} per open day", f"{ch:+.1f}%")
            c.metric("Total visits", f"{int(cur['Visits'])} vs {int(prev['Visits'])}")
            show(px.bar(ms.tail(2), x="Month_Label", y="Visits per open day", text="Visits per open day",
                        title="Latest month vs previous month"))
            if latest_month_is_partial(scope):
                st.caption("The latest month is incomplete, so compare visits per open day, not totals.")

    with t4:
        fc = forecast_next_days(fdf, scope)
        if fc.empty:
            note("info", "Need at least two weeks of data to estimate.")
        else:
            st.caption("A simple estimate: the average for the same weekday over the last 8 weeks, with a "
                       "range of one standard deviation. It is a planning aid, not a guarantee.")
            fig = go.Figure()
            fig.add_bar(x=fc["Date"].dt.strftime("%a %d %b"), y=fc["Expected visits"], name="Expected visits",
                        error_y=dict(type="data", symmetric=False,
                                     array=fc["Likely range high"] - fc["Expected visits"],
                                     arrayminus=fc["Expected visits"] - fc["Likely range low"]))
            fig.update_layout(title="Expected visits for the next open days", yaxis_title="Visits")
            show(fig)
            table(fc.assign(Date=fc["Date"].dt.strftime("%a %d %b %Y")).drop(columns="Weekday"),
                         hide_index=True)


# ================================================================ 7. PEAK HOURS
def page_peak():
    hero("⏰", "Peak Hour Analysis", "When the clinic is busiest, and when it is quiet",
         [f"{len(fdf):,} visits analysed", "Clinic hours 09:00 to 18:00"])
    load = hourly_load(fdf, scope)
    busiest = load.loc[load["Total visits"].idxmax()]
    quiet = load.loc[load["Total visits"].idxmin()]
    a, b, c = st.columns(3)
    a.metric("Busiest hour", busiest["Time slot"], f"{busiest['Average visits per open day']} visits/day",
             delta_color="off")
    b.metric("Quietest hour", quiet["Time slot"], f"{quiet['Average visits per open day']} visits/day",
             delta_color="off")
    c.metric("Visits before noon", f"{(fdf['Hour'] < 12).mean():.0%}")

    t1, t2, t3, t4 = st.tabs(["By hour", "By weekday and period", "Weekday x hour", "Planning guide"])
    with t1:
        st.markdown(hour_strip_html(load.to_dict("records")), unsafe_allow_html=True)
        show(px.bar(load, x="Time slot", y="Average visits per open day", color="Load level",
                    color_discrete_map={"High": "#d62728", "Moderate": "#ff7f0e", "Low": "#2ca02c"},
                    title="Average visits per open day, by hour"))
    with t2:
        l, r = st.columns(2)
        with l:
            per = fdf["Period"].value_counts().reindex(PERIOD_ORDER, fill_value=0).reset_index()
            per.columns = ["Period", "Visits"]
            show(px.pie(per, names="Period", values="Visits", title="Time of day"))
        with r:
            wd_days = scope.groupby("Weekday")["Date"].nunique()
            wd = (fdf.groupby("Weekday").size() / wd_days).dropna().reindex(
                [w for w in WEEKDAYS if w in wd_days.index]).round(1).reset_index()
            wd.columns = ["Weekday", "Visits per open day"]
            show(px.bar(wd, x="Weekday", y="Visits per open day", text="Visits per open day",
                        title="Average visits by weekday"))
    with t3:
        wd_days = scope.groupby("Weekday")["Date"].nunique()
        heat = fdf.groupby(["Weekday", "Hour"]).size().unstack(fill_value=0)
        heat = heat.reindex([w for w in WEEKDAYS if w in heat.index])
        heat = heat.div(wd_days.reindex(heat.index), axis=0).round(2)
        heat.columns = [f"{h:02d}:00" for h in heat.columns]
        show(px.imshow(heat, text_auto=True, aspect="auto", color_continuous_scale=T["heat"],
                       title="Average visits per open day (weekday x hour)"))
    with t4:
        st.caption("Load level compares each hour with the others: High = top quarter, Low = bottom quarter.")
        guide = load[["Time slot", "Average visits per open day", "Load level"]].copy()
        guide["Planning note"] = guide["Load level"].map({
            "High": "Keep the full team available",
            "Moderate": "Normal cover",
            "Low": "Good time for stock checks and record updates"})
        table(guide, hide_index=True)


# ================================================================ 8. BEDS
def page_beds():
    hero("🛏️", "Bed Usage Monitoring", "Short-term clinic bed availability, usage patterns and expected demand",
         [f"{TOTAL_BEDS} beds configured", "Not a hospital admission system"])
    t1, t2, t3 = st.tabs(["Right now", "Usage patterns", "Expected demand"])
    bed_visits = fdf[fdf["Bed_Used"] == "Yes"]

    with t1:
        occ, avail, pct, active = bed_status(all_df, NOW, TOTAL_BEDS)
        st.caption(f"As of {NOW:%d %b %Y, %H:%M}")
        a, b, c, d = st.columns(4)
        a.metric("Total beds", TOTAL_BEDS)
        b.metric("Occupied", occ)
        c.metric("Available", avail)
        d.metric("Occupancy", f"{pct:.0f}%")
        st.markdown(progress_html(pct, f"{occ} of {TOTAL_BEDS} beds occupied", f"{pct:.0f}%"),
                    unsafe_allow_html=True)
        if avail == 0:
            note("err", "All beds are occupied.")
        elif pct >= 80:
            note("warn", "Occupancy is high.")
        st.subheader("Bed map")
        busy = [(r["Health_Complaint"], r["Bed_End"]) for _, r in active.head(TOTAL_BEDS).iterrows()]
        l, r = st.columns([2, 1])
        with l:
            st.markdown(bed_map_html(busy, TOTAL_BEDS, NOW), unsafe_allow_html=True)
        with r:
            show(px.pie(names=["Occupied", "Available"], values=[occ, avail], hole=0.55,
                        title="Occupied vs available",
                        color_discrete_sequence=["#F43F5E", "#10B981"]), 300)

    with t2:
        if bed_visits.empty:
            note("info", "No bed use in the selected records.")
        else:
            mat = bed_matrix(fdf)
            a, b, c, d = st.columns(4)
            a.metric("Visits using a bed", f"{len(bed_visits) / len(fdf):.0%}")
            b.metric("Average duration", f"{bed_visits['Bed_Duration'].mean():.0f} min")
            c.metric("Most beds at once", int(mat.max(axis=1).max()))
            d.metric("Days at full capacity", int((mat.max(axis=1) >= TOTAL_BEDS).sum()))
            l, r = st.columns(2)
            with l:
                show(px.histogram(bed_visits, x="Bed_Duration", nbins=15, title="How long beds are used (minutes)"))
            with r:
                rate = fdf.groupby("Health_Complaint")["Bed_Used"].apply(lambda s: (s == "Yes").mean() * 100)
                rate = rate.round(1).sort_values().reset_index()
                rate.columns = ["Complaint", "% of visits using a bed"]
                show(px.bar(rate, x="% of visits using a bed", y="Complaint", orientation="h",
                            title="Bed use by complaint"))
            daily = bed_visits.groupby("Date").size().reset_index(name="Bed uses")
            show(px.bar(daily, x="Date", y="Bed uses", title="Bed uses per day"))

    with t3:
        if bed_visits.empty:
            note("info", "No bed use in the selected records.")
        else:
            mat = bed_matrix(fdf)
            avg = mat.mean().round(2)
            p90 = mat.quantile(0.9)
            exp = pd.DataFrame({"Time": [f"{h:02d}:00" for h in avg.index],
                                "Average beds in use": avg.values, "Busy-day level (90th pct)": p90.values})
            fig = px.bar(exp, x="Time", y="Average beds in use", title="Expected beds in use by hour")
            fig.add_scatter(x=exp["Time"], y=exp["Busy-day level (90th pct)"], mode="lines+markers",
                            name="Busy-day level")
            fig.add_hline(y=TOTAL_BEDS, line_dash="dash", annotation_text="Bed capacity")
            show(fig)
            st.caption("Based on past days: the bars show typical use; the line shows what a busy day (top 10%) "
                       "looks like.")


# ================================================================ 9. REPORTS
def page_reports():
    hero("📝", "Reports and Insights", "Plain-language findings and a downloadable report for the current filters",
         ["Auto-generated", f"{len(fdf):,} visits in view"])
    insights = build_insights(fdf, scope, TOTAL_BEDS)
    st.subheader("Automatic insights")
    insight_cards(insights)

    period_text = f"{fdf['Date'].min():%d %b %Y} to {fdf['Date'].max():%d %b %Y}"
    md = build_report_markdown(fdf, scope, TOTAL_BEDS, "Campus Clinic Visit Report", period_text)
    st.subheader("Report")
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇️ Report (Markdown)", md, "clinic_report.md", "text/markdown")
    c2.download_button("⬇️ Monthly summary (CSV)", monthly_summary(fdf, scope).to_csv(index=False),
                       "monthly_summary.csv", "text/csv")
    comp = fdf["Health_Complaint"].value_counts().rename_axis("Complaint").reset_index(name="Visits")
    c3.download_button("⬇️ Complaint summary (CSV)", comp.to_csv(index=False), "complaint_summary.csv", "text/csv")
    with st.expander("Preview the report"):
        st.markdown(md)

    st.subheader("Unusual complaint rises")
    al = complaint_alerts(fdf, scope)
    if al.empty:
        note("ok", "No unusual monthly rises found.")
    else:
        alert_cards(al)
    st.caption("Descriptive analysis only. It does not diagnose illness or recommend treatment.")


# ================================================================ 10. DATA MANAGEMENT
def page_data():
    hero("🗂️", "Data Management", "Check data quality, import and export records, back up and restore",
         [f"{len(raw_now_count()):,} rows in file", "CSV storage"])
    flash_message()
    t1, t2, t3 = st.tabs(["Data health", "Import and export", "Backup and reset"])
    raw_now = load_raw()

    with t1:
        a, b, c, d = st.columns(4)
        a.metric("Records in file", f"{len(raw_now):,}")
        b.metric("Valid records", f"{len(all_df):,}")
        c.metric("Rejected", len(raw_now) - len(all_df))
        d.metric("Months covered", all_df["Month"].nunique() if len(all_df) else 0)
        if load_issues:
            note("err", "Some records fail validation and are left out of the analysis:")
            table(pd.DataFrame({"Problem": list(load_issues), "Rows": list(load_issues.values())}),
                         hide_index=True)
        else:
            note("ok", "All records pass validation.")
        if len(all_df):
            st.write(f"Coverage: {all_df['Date'].min():%d %b %Y} to {all_df['Date'].max():%d %b %Y}")
            per_month = all_df.groupby("Month_Label", sort=False).size().reset_index(name="Records")
            show(px.bar(per_month, x="Month_Label", y="Records", title="Records per month"))
            st.write("Checks applied: valid date and HH:MM time, age 15-80, patient type Student/Faculty, "
                     "complaint present, Bed_Used Yes/No, unique Visit_ID. Bed duration is set to 0 when no "
                     "bed was used.")

    with t2:
        st.subheader("Export")
        st.download_button("⬇️ Download all records (CSV)", raw_now.to_csv(index=False),
                           "clinic_visits.csv", "text/csv")
        st.subheader("Import")
        st.caption("Upload a CSV with the columns: " + ", ".join(BASE_COLS[1:]) +
                   ". New Visit_IDs are assigned automatically.")
        up = st.file_uploader("CSV file", type="csv")
        if up is not None:
            inc = pd.read_csv(up, dtype=str)
            for col in BASE_COLS:
                if col not in inc.columns:
                    inc[col] = np.nan
            inc["Visit_ID"] = [f"TMP{i}" for i in range(len(inc))]
            ok, probs = clean_and_prepare(inc)
            st.write(f"**{len(ok)}** of {len(inc)} rows are valid.")
            if probs:
                table(pd.DataFrame({"Problem": list(probs), "Rows": list(probs.values())}), hide_index=True)
            if len(ok) and st.button(f"Add {len(ok)} valid rows"):
                start = int(next_visit_id(raw_now)[1:])
                add = inc[inc["Visit_ID"].isin(ok["Visit_ID"])].copy()
                add["Visit_ID"] = [f"V{start + i:05d}" for i in range(len(add))]
                save_raw(pd.concat([raw_now, add[BASE_COLS]], ignore_index=True))
                st.session_state["flash"] = f"{len(add)} records imported."
                st.rerun()

    with t3:
        if st.button("💾 Create a backup now"):
            os.makedirs(BACKUP_DIR, exist_ok=True)
            name = os.path.join(BACKUP_DIR, f"clinic_visits_{datetime.now():%Y%m%d_%H%M%S}.csv")
            shutil.copy(DATA_PATH, name)
            note("ok", f"Backup saved as {name}")
        st.divider()
        st.write("Restore the original sample dataset. This removes any records you added or edited.")
        sure = st.checkbox("I understand this replaces the current data")
        if st.button("↩️ Restore original dataset", disabled=not sure):
            shutil.copy(ORIGINAL_PATH, DATA_PATH)
            st.session_state["flash"] = "Original dataset restored."
            st.rerun()
        st.caption("On Streamlit Community Cloud, saved changes are lost when the app restarts. "
                   "Download the CSV to keep them.")


# ================================================================ router
{"Dashboard Overview": page_overview, "Patient Management": page_patient_management,
 "Patient Analytics": page_patient_analytics, "Health Complaint Analysis": page_complaints,
 "Seasonal Illness Monitoring": page_seasonal, "Visit Trend Analysis": page_trends,
 "Peak Hour Analysis": page_peak, "Bed Usage Monitoring": page_beds,
 "Reports and Insights": page_reports, "Data Management": page_data}[page]()
