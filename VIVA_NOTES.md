# Viva Notes

**One-line pitch:** a Streamlit dashboard that converts clinic visit records into live analytics and plain-language insights.

1. **Structure?** `app.py` is one file with three marked sections: data logic (pure pandas functions), UI theme (palettes, CSS, HTML components) and the Streamlit pages.
1b. **How does the dark/light switch work?** The sidebar toggle stores a boolean in `st.session_state`. On each rerun the app picks a palette, injects CSS variables for it, and applies matching colours to every Plotly chart and HTML table.
2. **Is the data real?** Synthetic and anonymised (same columns a real anonymised clinic export would have). No identifiers.
3. **What is "real-time"?** Saving a record writes to the CSV; Streamlit reruns the script, so every chart, KPI and insight recalculates. No external live feed is claimed.
4. **How does Streamlit work?** The script reruns top to bottom on each interaction; widgets return values; the sidebar radio selects the page.
5. **Cleaning/validation?** `clean_and_prepare` checks date, time, age 15-80, patient type, complaint, Bed_Used, duplicate IDs; rejected rows are counted and shown in Data Management.
6. **Why visits per open day?** Months have different numbers of working days (clinic closed Sundays), so raw totals mislead.
7. **Unusual days/complaints?** Days: mean + 2 SD. Complaints: a month's visits-per-day more than 1.5 SD above that complaint's own average (adjustable).
8. **Forecast?** Average of the same weekday over the last 8 weeks with a +/-1 SD range. Simple planning aid, not a guarantee.
9. **Bed occupancy?** A bed is in use at time T if start <= T < start + duration. Hourly occupancy is computed for every day, then averaged for expected demand.
10. **Pandas used?** groupby, crosstab, unstack, pd.cut, rolling mean, reindex, to_datetime, np.select/np.where.
11. **Limitations?** Not connected to clinic systems; temporary storage on Community Cloud; patterns describe reported visits, not causes; synthetic data.
12. **Future work?** Authorised database connection, login roles, better forecasting models.
