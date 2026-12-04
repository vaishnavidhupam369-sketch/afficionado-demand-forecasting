# Afficionado Coffee Roasters - Demand Forecasting

```bash
pip install -r requirements.txt
python generate_sample_data.py      # only if you don't have the real CSV
streamlit run app.py                # or upload the real CSV in the sidebar
```
Files: `forecasting.py` (series, features, models, metrics, intervals), `app.py` (dashboard).
Real CSV needs: transaction_date (or year+month+day), transaction_time, transaction_qty, unit_price, store_location, product_category.
