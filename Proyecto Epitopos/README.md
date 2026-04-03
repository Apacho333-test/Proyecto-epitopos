# 🧬 Predictor de Epítopos Lineales — Células B

Aplicación unificada en **Streamlit** que automatiza la predicción de epítopos lineales de células B integrando múltiples servidores:
- **IEDB** (Bepipred-1.0/2.0, Chou & Fasman, Emini, etc.)
- **BepiPred-3.0** (vía API web DTU)
- **ABCpred** (Scraping local)
- **BCEpred** (Scraping local)

## 🚀 Instalación y Ejecución

1.  Copia o descarga esta carpeta.
2.  Instala las dependencias necesarias:
    ```bash
    pip install -r requirements.txt
    ```
3.  Ejecuta la aplicación:
    ```bash
    streamlit run app.py
    ```

## 🛠️ Requisitos
- Python 3.8+
- Bibliotecas: Streamlit, Pandas, Plotly, Requests, BeautifulSoup4.
