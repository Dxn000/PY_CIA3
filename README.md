# Smart Campus Medical Clinic Analytics and Patient Visit Monitoring Dashboard
CHRIST University | Python, Streamlit, Pandas, NumPy, Plotly

A dashboard that turns clinic visit records into clear analytics on complaints, seasonal
illness patterns, visit trends, peak hours and bed usage.

## Modules
1. Dashboard Overview  2. Patient Management  3. Patient Analytics  4. Health Complaint Analysis
5. Seasonal Illness Monitoring  6. Visit Trend Analysis  7. Peak Hour Analysis
8. Bed Usage Monitoring  9. Reports and Insights  10. Data Management

## Look and feel
- Custom UI: gradient page banners, card-style metrics and charts, pill tabs, bed map and hourly load strip
- **Dark / light mode switch** at the top of the sidebar (charts, tables and widgets all follow it)
- Theme colours are defined once in the THEME section of `app.py`, so they are easy to change

## Extra features
- Sidebar filters (date range, patient type) apply across the dashboard
- Automatic plain-language insights and a downloadable report
- Unusual-rise alerts for complaints (adjustable sensitivity)
- Season view (Summer, Monsoon, Post-monsoon, Winter)
- Next-7-days visit estimate, hourly load guide, expected bed demand by hour
- Add, search, edit and delete visit records with validation
- Data health checks, CSV import, backup and restore

## Files
- `app.py` - the whole application in one file (data logic, theme and the 10 pages, in clearly marked sections)
- `.streamlit/config.toml` - base theme settings
- `data/clinic_visits.csv` - working dataset (8 columns); `data/clinic_visits_original.csv` - untouched copy

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Data
Synthetic, anonymised sample data: 4,328 visits, June 2025 to May 2026. Columns: Visit_ID, Visit_Date,
Visit_Time, Patient_Category, Age, Health_Complaint, Bed_Used, Bed_Duration (minutes). No names, register
numbers or phone numbers. Other fields (month, weekday, hour, age group, season) are derived by the app,
so newly added records work automatically.

## Live-updating behaviour
Records added in Patient Management are saved to the CSV and every page recalculates on the next run.
This is real-time-style analytics on entered records, not a connection to any clinic system.

## Deploy
Push to GitHub, then at share.streamlit.io choose the repo and `app.py`. Community Cloud storage is
temporary, so added records reset on restart; use the download button in Data Management to keep them.

Descriptive analysis only. Not for diagnosis or treatment.
