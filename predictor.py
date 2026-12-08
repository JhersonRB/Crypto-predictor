import pandas as pd
import yfinance as yf
from prophet import Prophet


def load_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Descarga datos históricos desde Yahoo Finance y los prepara para Prophet."""
    try:
        df = yf.download(ticker, start=start_date, end=end_date, progress=False)
    except Exception:
        return pd.DataFrame()

    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    if "Date" not in df.columns or "Open" not in df.columns:
        return pd.DataFrame()

    df = df[["Date", "Open"]].rename(columns={"Date": "ds", "Open": "y"})
    df["ds"] = pd.to_datetime(df["ds"]).dt.tz_localize(None)
    df["y"] = pd.to_numeric(df["y"], errors="coerce")

    return df.dropna().reset_index(drop=True)


def train_and_predict(
    df: pd.DataFrame, periods: int, exclude_weekends: bool = False
) -> tuple[Prophet, pd.DataFrame]:
    """Entrena el modelo Prophet y genera la predicción futura."""
    model = Prophet(seasonality_mode="multiplicative")
    model.fit(df)

    future = model.make_future_dataframe(periods=periods)
    if exclude_weekends:
        future = future[future["ds"].dt.dayofweek < 5]

    forecast = model.predict(future)
    return model, forecast
