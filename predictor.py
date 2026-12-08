import os
from pathlib import Path
import pandas as pd
import yfinance as yf
from prophet import Prophet


def _configure_windows_stan_path() -> None:
    """Añade la ruta de tbb.dll al PATH en Windows para evitar el error 3236495362."""
    if os.name != "nt":
        return

    import prophet

    search_roots = [Path(prophet.__file__).resolve().parent]
    home_cmdstan = Path.home() / ".cmdstan"
    if home_cmdstan.exists():
        search_roots.append(home_cmdstan)

    for root in search_roots:
        for tbb_dll in root.rglob("tbb.dll"):
            tbb_dir = str(tbb_dll.parent)
            if tbb_dir not in os.environ.get("PATH", ""):
                os.environ["PATH"] = tbb_dir + os.pathsep + os.environ.get("PATH", "")


_configure_windows_stan_path()


def load_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Descarga datos históricos desde Yahoo Finance y los prepara para Prophet."""
    df = yf.download(ticker, start=start_date, end=end_date, progress=False)

    if df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    df = df[["Date", "Open"]].rename(columns={"Date": "ds", "Open": "y"})
    df["ds"] = pd.to_datetime(df["ds"]).dt.tz_localize(None)
    df["y"] = pd.to_numeric(df["y"], errors="coerce")

    return df.dropna()


def train_and_predict(
    df: pd.DataFrame, periods: int, exclude_weekends: bool = False
) -> tuple[Prophet, pd.DataFrame]:
    """Entrena el modelo Prophet y genera la predicción futura."""
    if len(df) < 2:
        raise ValueError("Se necesitan al menos 2 días de datos históricos para predecir.")

    model = Prophet(seasonality_mode="multiplicative")
    model.fit(df)

    future = model.make_future_dataframe(periods=periods)
    if exclude_weekends:
        future = future[future["ds"].dt.dayofweek < 5]

    forecast = model.predict(future)
    return model, forecast