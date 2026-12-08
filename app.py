from datetime import date, timedelta
import pandas as pd
import plotly.graph_objects as go
from prophet.plot import plot_components_plotly
import streamlit as st

from predictor import load_data, train_and_predict

st.set_page_config(page_title="Predictor Financiero", layout="wide")

st.title("📈 Predicción de Mercados Financieros")
st.markdown(
    "Herramienta interactiva con **Prophet** y **Yahoo Finance**. "
    "*Aviso: Proyecto con fines educativos, no constituye asesoramiento financiero.*"
)

st.sidebar.header("Configuración")

popular_tickers = ["BTC-USD", "ETH-USD", "SOL-USD", "AAPL", "TSLA", "Otro..."]
selection = st.sidebar.selectbox("Activo financiero", popular_tickers)

if selection == "Otro...":
    ticker = st.sidebar.text_input("Escribe el ticker de Yahoo Finance", value="ADA-USD").strip().upper()
else:
    ticker = selection

today = date.today()
start_date = st.sidebar.date_input("Fecha de inicio", value=date(2024, 1, 1))
end_date = st.sidebar.date_input("Fecha de fin", value=today)

periods = st.sidebar.slider("Días a predecir", min_value=7, max_value=365, value=60)
exclude_weekends = st.sidebar.checkbox(
    "Excluir fines de semana",
    value=False,
    help="Actívalo si analizas acciones tradicionales que no operan sábados ni domingos.",
)

run_button = st.sidebar.button("Generar Predicción", type="primary")


@st.cache_data(ttl=3600)
def get_cached_data(t: str, start: str, end: str) -> pd.DataFrame:
    return load_data(t, start, end)


if run_button:
    if not ticker:
        st.error("Por favor, introduce un símbolo de activo válido.")
    elif start_date >= end_date:
        st.error("La fecha de inicio debe ser anterior a la fecha de fin.")
    else:
        with st.spinner(f"Descargando datos de {ticker} y entrenando modelo..."):
            df = get_cached_data(
                ticker,
                start_date.strftime("%Y-%m-%d"),
                end_date.strftime("%Y-%m-%d"),
            )

            if df.empty:
                st.error(f"No se encontraron datos para '{ticker}'. Revisa que el símbolo exista en Yahoo Finance.")
            elif len(df) < 2:
                st.warning("Se necesitan al menos 2 días de datos históricos. Amplía el rango de fechas.")
            else:
                model, forecast = train_and_predict(df, periods, exclude_weekends)

                next_day = pd.Timestamp(today + timedelta(days=1))
                pred_row = forecast[forecast["ds"] == next_day]
                if pred_row.empty:
                    pred_row = forecast.iloc[[-1]]

                pred_date = pred_row["ds"].dt.strftime("%Y-%m-%d").item()
                pred_val = float(pred_row["yhat"].item())
                last_real = float(df["y"].iloc[-1])

                col1, col2 = st.columns(2)
                col1.metric("Último precio real registrado", f"${last_real:,.2f}")
                col2.metric(f"Predicción ({pred_date})", f"${pred_val:,.2f}")

                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=forecast["ds"],
                        y=forecast["yhat_upper"],
                        mode="lines",
                        line=dict(width=0),
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=forecast["ds"],
                        y=forecast["yhat_lower"],
                        mode="lines",
                        line=dict(width=0),
                        fill="tonexty",
                        fillcolor="rgba(0, 176, 246, 0.2)",
                        name="Intervalo de confianza",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=df["ds"],
                        y=df["y"],
                        mode="lines",
                        name="Precio real (Apertura)",
                        line=dict(color="#1f77b4", width=2),
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=forecast["ds"],
                        y=forecast["yhat"],
                        mode="lines",
                        name="Predicción (Prophet)",
                        line=dict(color="#ff7f0e", width=2, dash="dash"),
                    )
                )

                fig.update_layout(
                    title=f"Histórico y Predicción para {ticker}",
                    xaxis_title="Fecha",
                    yaxis_title="Precio (USD)",
                    hovermode="x unified",
                    xaxis=dict(
                        rangeselector=dict(
                            buttons=[
                                dict(count=1, label="1m", step="month", stepmode="backward"),
                                dict(count=6, label="6m", step="month", stepmode="backward"),
                                dict(count=1, label="1a", step="year", stepmode="backward"),
                                dict(step="all", label="Todo"),
                            ]
                        ),
                        rangeslider=dict(visible=True),
                        type="date",
                    ),
                )

                st.plotly_chart(fig, use_container_width=True)

                with st.expander("Ver análisis técnico de tendencias (Componentes de Prophet)"):
                    try:
                        fig_comp = plot_components_plotly(model, forecast)
                        st.plotly_chart(fig_comp, use_container_width=True)
                    except Exception as e:
                        st.info(f"No se pudieron generar los componentes gráficos en esta versión: {e}")
else:
    st.info("Ajusta los parámetros en el menú de la izquierda y pulsa **Generar Predicción**.")
