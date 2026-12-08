# 📈 Predictor de Mercados Financieros

Aplicación web interactiva para analizar y proyectar series temporales de criptomonedas y acciones utilizando **Meta Prophet**, **Yahoo Finance** y **Plotly**.

## ✨ Funcionalidades
- Selección dinámica de cualquier activo disponible en Yahoo Finance (`BTC-USD`, `ETH-USD`, `AAPL`, etc.).
- Filtro interactivo de rango histórico de fechas y horizonte de predicción (7 a 365 días).
- Opción para excluir fines de semana en activos bursátiles tradicionales.
- Visualización interactiva con intervalos de confianza y descomposición de tendencias.

## 🚀 Ejecución local
```bash
pip install -r requirements.txt
streamlit run app.py
