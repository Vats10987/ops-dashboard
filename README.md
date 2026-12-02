# Operations KPI Dashboard (Streamlit + Plotly)

Interactive dashboard on real order data (UCI Online Retail, 541,909 order lines):

1. **Data validation:** row counts at every cleaning step and a revenue reconciliation check
2. **KPIs:** revenue, orders, customers, average order value, monthly revenue
3. **Anomaly detection:** daily order volume vs. a rolling median, using a robust z-score (adjustable threshold)
4. **Weekly demand pattern:** average orders by weekday for planning and staffing
5. **Forecast:** 8-week daily forecast, seasonal-naive baseline vs. Holt-Winters, scored by WAPE

Filter by country in the sidebar. Run locally: `pip install -r requirements.txt && streamlit run app.py`
