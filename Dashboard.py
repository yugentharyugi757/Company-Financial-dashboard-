# Company Financial Insights Dashboard

import streamlit as st
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from datetime import datetime

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Financial Insights Dashboard",
    layout="wide"
)

# ---------------- TITLE ----------------

st.title("Company Financial Insights Dashboard")
st.write("Stock Analysis and ARIMA Forecasting Dashboard")

# ---------------- SIDEBAR ----------------

st.sidebar.header("Dashboard Settings")

ticker1 = st.sidebar.text_input(
    "Primary Company Ticker",
    value="AAPL"
)

compare = st.sidebar.checkbox(
    "Compare with Another Company"
)

ticker2 = None

if compare:
    ticker2 = st.sidebar.text_input(
        "Second Company Ticker",
        value="MSFT"
    )

start_date = st.sidebar.date_input(
    "Start Date",
    value=datetime(2020, 1, 1)
)

end_date = st.sidebar.date_input(
    "End Date",
    value=datetime.today()
)

forecast_days = st.sidebar.slider(
    "Forecast Days",
    min_value=7,
    max_value=90,
    value=30
)

# ---------------- LOAD DATA FUNCTION ----------------

@st.cache_data
def load_data(ticker):

    try:
        data = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            auto_adjust=True,
            progress=False
        )

        data = data.dropna()

        return data

    except Exception as e:

        st.error(f"Error loading data for {ticker}: {e}")
        return pd.DataFrame()

# ---------------- FETCH DATA ----------------

df1 = load_data(ticker1)

df2 = pd.DataFrame()

if compare and ticker2:
    df2 = load_data(ticker2)

# ---------------- MAIN DASHBOARD ----------------

if not df1.empty:

    # ---------------- SAFE VALUE EXTRACTION ----------------

    latest_close = float(df1["Close"].to_numpy().flatten()[-1])
    highest_price = float(df1["High"].to_numpy().flatten().max())
    lowest_price = float(df1["Low"].to_numpy().flatten().min())
    avg_volume = float(df1["Volume"].to_numpy().flatten().mean())

    # ---------------- METRICS ----------------

    st.subheader("Key Financial Metrics")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Latest Closing Price",
        f"${latest_close:.2f}"
    )

    col2.metric(
        "Highest Price",
        f"${highest_price:.2f}"
    )

    col3.metric(
        "Lowest Price",
        f"${lowest_price:.2f}"
    )

    col4.metric(
        "Average Volume",
        f"{avg_volume:,.0f}"
    )

    st.divider()

    # ---------------- STOCK PRICE CHART ----------------

    st.subheader(f"{ticker1.upper()} Historical Closing Prices")

    fig1, ax1 = plt.subplots(figsize=(12, 5))

    ax1.plot(
        df1.index,
        df1["Close"].to_numpy().flatten(),
        linewidth=2
    )

    ax1.set_xlabel("Date")
    ax1.set_ylabel("Price")
    ax1.set_title(f"{ticker1.upper()} Stock Trend")

    st.pyplot(fig1)

    # ---------------- COMPARISON CHART ----------------

    if compare and not df2.empty:

        st.subheader("Comparative Stock Performance")

        fig2, ax2 = plt.subplots(figsize=(12, 5))

        ax2.plot(
            df1.index,
            df1["Close"].to_numpy().flatten(),
            linewidth=2,
            label=ticker1.upper()
        )

        ax2.plot(
            df2.index,
            df2["Close"].to_numpy().flatten(),
            linewidth=2,
            label=ticker2.upper()
        )

        ax2.set_xlabel("Date")
        ax2.set_ylabel("Price")
        ax2.set_title("Stock Comparison")

        ax2.legend()

        st.pyplot(fig2)

    st.divider()

    # ---------------- FORECAST FUNCTION ----------------

    def forecast_stock(data, ticker):

        close_prices = data["Close"].to_numpy().flatten()

        model = ARIMA(
            close_prices,
            order=(5, 1, 0)
        )

        model_fit = model.fit()

        forecast = model_fit.forecast(
            steps=forecast_days
        )

        future_dates = pd.date_range(
            start=data.index[-1],
            periods=forecast_days + 1,
            freq="D"
        )[1:]

        # ---------------- FORECAST CHART ----------------

        fig, ax = plt.subplots(figsize=(12, 5))

        ax.plot(
            data.index,
            close_prices,
            linewidth=2,
            label="Historical Data"
        )

        ax.plot(
            future_dates,
            forecast,
            linestyle="dashed",
            linewidth=2,
            label="Forecasted Data"
        )

        ax.set_xlabel("Date")
        ax.set_ylabel("Price")

        ax.set_title(
            f"{ticker.upper()} Forecast Analysis"
        )

        ax.legend()

        st.pyplot(fig)

        return float(forecast[-1])

    # ---------------- FORECAST SECTION ----------------

    st.subheader("ARIMA Forecasting")

    st.markdown(
        f"### Forecast for {ticker1.upper()}"
    )

    predicted_price1 = forecast_stock(
        df1,
        ticker1
    )

    current_price1 = float(
        df1["Close"].to_numpy().flatten()[-1]
    )

    if predicted_price1 > current_price1:

        st.success(
            f"{ticker1.upper()} is expected to show positive growth."
        )

    else:

        st.warning(
            f"{ticker1.upper()} may show weaker market movement."
        )

    # ---------------- SECOND STOCK FORECAST ----------------

    if compare and not df2.empty:

        st.markdown(
            f"### Forecast for {ticker2.upper()}"
        )

        predicted_price2 = forecast_stock(
            df2,
            ticker2
        )

        current_price2 = float(
            df2["Close"].to_numpy().flatten()[-1]
        )

        # ---------------- INVESTMENT INSIGHT ----------------

        st.subheader("Investment Insight")

        growth1 = predicted_price1 - current_price1
        growth2 = predicted_price2 - current_price2

        better_stock = (
            ticker1.upper()
            if growth1 > growth2
            else ticker2.upper()
        )

        st.info(
            f"{better_stock} shows stronger projected growth based on ARIMA forecasting."
        )

    # ---------------- HISTORICAL DATA ----------------

    st.subheader("Historical Stock Data")

    st.dataframe(
        df1.tail(15)
    )

else:

    st.error(
        "Unable to retrieve stock data. Please verify the ticker symbol."
    )