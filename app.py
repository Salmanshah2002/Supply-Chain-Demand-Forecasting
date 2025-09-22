"""
Supply Chain Forecasting App (Streamlit)
- Simple, practical forecasting using lag features + RandomForest
- Optionally use Prophet if installed
- Drop-in: `streamlit run app.py`
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
import plotly.express as px
from datetime import timedelta

# Try to import Prophet (optional)
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except Exception:
    PROPHET_AVAILABLE = False

st.set_page_config(page_title="Supply Chain Forecasting", layout="wide")

# ---------------------------
# Helpers / Feature creation
# ---------------------------
def load_data(uploaded_file):
    df = pd.read_csv(uploaded_file)
    if 'date' not in df.columns:
        raise ValueError("CSV must contain a 'date' column")
    # Normalize column names
    df = df.rename(columns={c: c.lower() for c in df.columns})
    if 'sales' not in df.columns:
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        if len(numeric_cols) == 0:
            raise ValueError("CSV must include a numeric column for demand (named 'sales' is preferred)")
        df = df.rename(columns={numeric_cols[0]: 'sales'})
    # Flexible date parsing
    df['date'] = pd.to_datetime(
        df['date'],
        errors='coerce',              # invalid formats → NaT
        dayfirst=True,                # handles DD/MM/YYYY
        infer_datetime_format=True    # pandas auto-detects formats
    )
    df = df.dropna(subset=['date'])  # drop rows with unrecognized dates
    df = df.sort_values('date').reset_index(drop=True)
    return df[['date', 'sales']]

def create_lag_features(df, lags=[1,2,3,7,14,28]):
    df = df.copy()
    for lag in lags:
        df[f'lag_{lag}'] = df['sales'].shift(lag)
    df['roll_mean_7'] = df['sales'].shift(1).rolling(window=7, min_periods=1).mean()
    df['roll_std_7'] = df['sales'].shift(1).rolling(window=7, min_periods=1).std().fillna(0)
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_month'] = df['date'].dt.day
    df['month'] = df['date'].dt.month
    df = df.dropna().reset_index(drop=True)
    return df

def train_random_forest(X, y):
    tscv = TimeSeriesSplit(n_splits=3)
    maes, rmses = [], []
    for train_idx, val_idx in tscv.split(X):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        maes.append(mean_absolute_error(y_val, preds))
        rmses.append(mean_squared_error(y_val, preds, squared=False))
    final_model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    final_model.fit(X, y)
    cv_stats = {'mae_mean': np.mean(maes), 'rmse_mean': np.mean(rmses)}
    return final_model, cv_stats

def iterative_forecast(model, history_df, forecast_horizon, lags=[1,2,3,7,14,28]):
    history = history_df.copy()
    preds = []
    current_date = history['date'].max()
    for step in range(forecast_horizon):
        next_date = current_date + timedelta(days=1)
        row = {}
        for lag in lags:
            lag_date = next_date - timedelta(days=lag)
            val = history.loc[history['date'] == lag_date, 'sales']
            row[f'lag_{lag}'] = float(val.values[0]) if not val.empty else np.nan
        recent = history.loc[history['date'] < next_date].tail(7)['sales']
        row['roll_mean_7'] = float(recent.mean()) if len(recent) > 0 else np.nan
        row['roll_std_7'] = float(recent.std()) if len(recent) > 0 else 0.0
        row['day_of_week'] = next_date.weekday()
        row['day_of_month'] = next_date.day
        row['month'] = next_date.month
        row_series = pd.Series(row).fillna(history['sales'].mean())
        X = row_series.values.reshape(1, -1)
        yhat = model.predict(X)[0]
        preds.append({'date': next_date, 'sales': float(yhat)})
        history = history.append({'date': next_date, 'sales': float(yhat)}, ignore_index=True)
        current_date = next_date
    preds_df = pd.DataFrame(preds)
    return preds_df

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("📦 Supply Chain Demand Forecasting (Simple & Practical)")
st.markdown("""
Upload your historical demand CSV (`date,sales`) and get a forecast.
This app uses a RandomForest on lag features (robust, easy to explain).
Optional: use Prophet if installed.
""")

uploaded = st.file_uploader("Upload CSV file (date,sales)", type=['csv'])
use_prophet = st.checkbox("Use Prophet (if installed)", value=False)
forecast_horizon = st.number_input("Forecast horizon (days)", min_value=1, max_value=365, value=14, step=1)
train_button = st.button("Train & Forecast")

if uploaded is not None:
    try:
        df_raw = load_data(uploaded)
    except Exception as e:
        st.error(f"Error loading CSV: {e}")
        st.stop()

    st.subheader("Uploaded data (top rows)")
    st.dataframe(df_raw.head(10))

    fig = px.line(df_raw, x='date', y='sales', title='Historical Demand')
    st.plotly_chart(fig, use_container_width=True)

    if train_button:
        with st.spinner("Preparing data..."):
            if use_prophet and PROPHET_AVAILABLE:
                st.info("Prophet mode selected — training Prophet model.")
                prophet_df = df_raw.rename(columns={'date': 'ds', 'sales': 'y'})[['ds', 'y']]
                m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=False)
                m.fit(prophet_df)
                future = m.make_future_dataframe(periods=forecast_horizon)
                forecast = m.predict(future)
                forecast_df = forecast[['ds', 'yhat']].tail(forecast_horizon)
                forecast_df = forecast_df.rename(columns={'ds': 'date', 'yhat': 'sales'}).reset_index(drop=True)
                st.subheader("Prophet Forecast")
                st.dataframe(forecast_df)
                fig2 = px.line()
                fig2.add_scatter(x=df_raw['date'], y=df_raw['sales'], mode='lines', name='history')
                fig2.add_scatter(x=forecast_df['date'], y=forecast_df['sales'], mode='lines+markers', name='forecast')
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.info("Training RandomForest pipeline (lag features).")
                df_feat = create_lag_features(df_raw)
                feature_cols = [c for c in df_feat.columns if c not in ['date','sales']]
                X = df_feat[feature_cols]
                y = df_feat['sales']
                model, cv_stats = train_random_forest(X, y)
                st.success(f"Model trained. CV MAE: {cv_stats['mae_mean']:.2f}, RMSE: {cv_stats['rmse_mean']:.2f}")

                preds_df = iterative_forecast(model, df_raw, forecast_horizon)
                st.subheader("Forecast (next days)")
                st.dataframe(preds_df)

                combined = pd.concat([df_raw[['date','sales']], preds_df[['date','sales']]], ignore_index=True)
                fig3 = px.line(combined, x='date', y='sales', title='History + Forecast')
                last_hist = df_raw['date'].max()
                fig3.add_vline(x=last_hist, line_dash="dash", annotation_text="Forecast start")
                st.plotly_chart(fig3, use_container_width=True)

        st.balloons()
else:
    st.info("Upload historical demand CSV to begin. Example file: `example_sales.csv`")

st.markdown("---")
st.markdown("**Notes:** Adjust CSV date format if needed. Best format is `YYYY-MM-DD`.")
