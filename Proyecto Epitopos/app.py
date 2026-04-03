"""
app.py — Aplicación principal Streamlit para predicción de epítopos
lineales de células B.

Integra: IEDB · BepiPred-3.0 · ABCpred · BCEpred

Ejecutar con:
    streamlit run app.py
"""

import io
import warnings
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

warnings.filterwarnings("ignore")

# ── Imports propios ───────────────────────────────────────────────────────────
from utils.fasta_parser import clean_fasta, validate_length
from utils.harmonizer import build_master_df, expand_abcpred, merge_all_predictors
from utils.consensus import apply_consensus, get_epitope_regions, DEFAULT_THRESHOLDS
from predictors.iedb import run_iedb, IEDB_METHODS
from predictors.bepipred import run_bepipred
from predictors.abcpred import run_abcpred
from predictors.bcepred import run_bcepred, BCEPRED_PROPERTIES


# ══════════════════════════════════════════════════════════════════════════════
# FUNCIONES AUXILIARES DE VISUALIZACIÓN Y EXPORTACIÓN
# ══════════════════════════════════════════════════════════════════════════════

def _gradient_style(styler, col: str, cmap: str = "YlOrRd"):
    """
    Aplica un degradado de color a una columna numérica.
    Usa background_gradient (requiere matplotlib) con fallback manual sin dependencias.
    """
    try:
        return styler.background_gradient(subset=[col], cmap=cmap)
    except ImportError:
        def _color_col(series):
            mn, mx = series.min(), series.max()
            rng = mx - mn if mx != mn else 1
            styles = []
            for v in series:
                norm = (v - mn) / rng
                r, g, b = 255, int(255 * (1 - norm * 0.8)), int(50 * (1 - norm))
                styles.append(f"background-color: rgb({r},{g},{b})")
            return styles
        return styler.apply(_color_col, subset=[col])


def _create_consensus_plot(
    df: pd.DataFrame,
    thresholds: dict,
    active_predictors: dict,
) -> go.Figure:
    """Genera el gráfico interactivo Plotly con curvas de score y zonas de consenso."""

    fig = go.Figure()

    colors = {
        "score_abcpred": "#2E86AB",
        "score_bepipred": "#E84855",
        "score_iedb": "#F4A261",
        "score_bcepred": "#2A9D8F",
    }

    labels = {
        "score_abcpred": "ABCpred",
        "score_bepipred": "BepiPred-3.0",
        "score_iedb": "IEDB",
        "score_bcepred": "BCEpred",
    }

    x = df["position"].tolist()

    # Curvas de score (solo predictores activos)
    for col, color in colors.items():
        is_active = active_predictors.get(col, False)
        if col in df.columns and is_active:
            fig.add_trace(go.Scatter(
                x=x,
                y=df[col].tolist(),
                name=labels[col],
                line=dict(color=color, width=2),
                mode="lines",
                hovertemplate=(
                    f"<b>{labels[col]}</b><br>"
                    "Posición: %{x}<br>"
                    "Score: %{y:.3f}<extra></extra>"
                ),
            ))

    # Líneas de umbral (punteadas)
    for col, thr in thresholds.items():
        is_active = active_predictors.get(col, False)
        if col in df.columns and is_active and col in colors:
            fig.add_hline(
                y=thr,
                line=dict(color=colors[col], width=1, dash="dot"),
                annotation_text=f"Umbral {labels[col]}: {thr:.2f}",
                annotation_position="right",
                opacity=0.6,
            )

    # Sombreado de zonas de consenso
    if "consensus" in df.columns:
        _add_shading(fig, df)

    fig.update_layout(
        title=dict(
            text="Predicción de Epítopos Lineales — Consenso Multimétodo",
            font=dict(size=16, color="#1A1A2E"),
        ),
        xaxis=dict(
            title="Posición del Residuo (aa)",
            showgrid=True,
            gridcolor="rgba(200,200,200,0.3)",
        ),
        yaxis=dict(
            title="Score Normalizado [0 – 1]",
            range=[0, 1.08],
            showgrid=True,
            gridcolor="rgba(200,200,200,0.3)",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        hovermode="x unified",
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=520,
        margin=dict(l=60, r=20, t=80, b=60),
    )

    return fig


def _add_shading(fig: go.Figure, df: pd.DataFrame) -> None:
    """Agrega rectángulos verdes semitransparentes en zonas de consenso."""
    in_region = False
    region_start = None

    for _, row in df.iterrows():
        pos = float(row["position"])
        is_epitope = bool(row.get("consensus", False))

        if is_epitope and not in_region:
            in_region = True
            region_start = pos
        elif not is_epitope and in_region:
            fig.add_vrect(
                x0=region_start - 0.5,
                x1=pos - 0.5,
                fillcolor="rgba(42, 157, 143, 0.15)",
                layer="below",
                line_width=0,
                annotation_text="Epítopo",
                annotation_position="top left",
                annotation_font_size=9,
                annotation_font_color="#2A9D8F",
            )
            in_region = False

    if in_region:
        max_pos = float(df["position"].max())
        fig.add_vrect(
            x0=float(region_start) - 0.5,
            x1=max_pos + 0.5,
            fillcolor="rgba(42, 157, 143, 0.15)",
            layer="below",
            line_width=0,
        )


def _prepare_csv(df: pd.DataFrame) -> bytes:
    """Prepara el DataFrame para descarga como CSV (UTF-8 con BOM para Excel)."""
    output = io.BytesIO()
    df.to_csv(output, index=False, encoding="utf-8-sig")
    return output.getvalue()


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURACIÓN DE LA PÁGINA
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Predictor de Epítopos B — Células B Lineales",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS personalizado para mejorar la apariencia
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1A1A2E 0%, #16213E 50%, #0F3460 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .main-header h1 { color: white !important; margin: 0; font-size: 2rem; }
    .main-header p { color: #A8D8EA !important; margin: 0.5rem 0 0 0; }
    .metric-card {
        background: #F0F4F8;
        border-left: 4px solid #2E86AB;
        border-radius: 8px;
        padding: 1rem;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2E86AB, #0F3460);
        border: none;
        font-size: 1.1rem;
        padding: 0.75rem;
        border-radius: 8px;
    }
    .predictor-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: bold;
        margin: 2px;
    }
    .badge-ok { background: #d4edda; color: #155724; }
    .badge-warn { background: #fff3cd; color: #856404; }
    .badge-err { background: #f8d7da; color: #721c24; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# HEADER PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="main-header">
    <h1>🧬 Predictor de Epítopos Lineales de Células B</h1>
    <p>Integra <b>IEDB</b> · <b>BepiPred-3.0</b> · <b>ABCpred</b> · <b>BCEpred</b>
    para identificar epítopos por consenso multimétodo.</p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Parámetros de predicción
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.header("⚙️ Parámetros de Predicción")

    # ── Umbrales de consenso ─────────────────────────────────────────────────
    with st.expander("📊 Umbrales de Consenso", expanded=True):
        st.markdown(
            "Un residuo es **epítopo** solo si supera **simultáneamente** "
            "todos los umbrales de los predictores con datos."
        )
        thr_abcpred = st.slider(
            "Umbral ABCpred",
            min_value=0.10, max_value=0.99, value=0.51, step=0.01,
            help="Score mínimo de ABCpred (normalizado) para considerar epítopo.",
        )
        thr_bepipred = st.slider(
            "Umbral BepiPred-3.0",
            min_value=0.10, max_value=0.99, value=0.50, step=0.01,
            help="Score mínimo de BepiPred-3.0.",
        )
        thr_iedb = st.slider(
            "Umbral IEDB",
            min_value=0.10, max_value=0.99, value=0.50, step=0.01,
            help="Score mínimo de IEDB (normalizado).",
        )
        thr_bcepred = st.slider(
            "Umbral BCEpred",
            min_value=0.10, max_value=0.99, value=0.50, step=0.01,
            help="Score mínimo de BCEpred (normalizado).",
        )

    # ── Parámetros ABCpred ───────────────────────────────────────────────────
    with st.expander("🔬 Parámetros ABCpred"):
        abc_window = st.selectbox(
            "Tamaño de ventana (aa)",
            options=[10, 12, 14, 16],
            index=3,
            help="Longitud del péptido de ventana en ABCpred.",
        )

    # ── Parámetros BCEpred ───────────────────────────────────────────────────
    with st.expander("🔬 Parámetros BCEpred"):
        bce_property = st.selectbox(
            "Propiedad fisicoquímica",
            options=list(BCEPRED_PROPERTIES.keys()),
            index=0,
        )

    # ── Parámetros IEDB ──────────────────────────────────────────────────────
    with st.expander("🔬 Parámetros IEDB"):
        iedb_method = st.selectbox(
            "Método de predicción",
            options=list(IEDB_METHODS.keys()),
            index=0,
        )

    # ── Parámetros de epítopo ─────────────────────────────────────────────────
    with st.expander("📏 Filtro de Epítopos"):
        min_epitope_len = st.number_input(
            "Longitud mínima de epítopo (aa)",
            min_value=4, max_value=20, value=6,
            help="Solo se reportan regiones continuas de al menos este largo.",
        )

    st.divider()
    st.caption("🧬 **B-Cell Epitope Predictor** v1.0")
    st.caption("Desarrollado para análisis bioinformático de secuencias proteicas.")


# Recopilar umbrales
thresholds = {
    "score_abcpred": thr_abcpred,
    "score_bepipred": thr_bepipred,
    "score_iedb": thr_iedb,
    "score_bcepred": thr_bcepred,
}


# ══════════════════════════════════════════════════════════════════════════════
# PANEL PRINCIPAL — Entrada de secuencia
# ══════════════════════════════════════════════════════════════════════════════

st.header("① Ingresa tu secuencia FASTA")

# Inicializar con cadena vacía para evitar UnboundLocalError
raw_fasta_text = ""

col_text, col_file = st.columns([3, 2])

with col_text:
    raw_fasta_text = st.text_area(
        "Secuencia FASTA (pega aquí)",
        height=200,
        placeholder=(
            ">NombreProteina\n"
            "MKTIIALSYIFCLVFA..."
        ),
        help=(
            "Puedes incluir el encabezado '>' o solo la secuencia de aminoácidos. "
            "Se aceptan los 20 aminoácidos estándar."
        ),
    )

with col_file:
    st.markdown("**O carga un archivo:**")
    uploaded_file = st.file_uploader(
        "Archivo FASTA",
        type=["fasta", "fa", "txt"],
        help="Archivo FASTA. Se usará la primera secuencia si hay varias.",
        label_visibility="collapsed",
    )
    if uploaded_file:
        raw_fasta_text = uploaded_file.read().decode("utf-8", errors="replace")
        st.success(f"✅ Archivo cargado: `{uploaded_file.name}`")

    st.markdown("**Ejemplo rápido:**")
    if st.button("📋 Usar secuencia de ejemplo (HEL)", use_container_width=True):
        raw_fasta_text = (
            ">Test_HEL_Hen_Egg_Lysozyme\n"
            "KVFGRCELAAAMI KRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRT"
            "PGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"
        )

    st.markdown("**Secuencia de ejemplo disponible:**")
    try:
        with open("assets/example.fasta", "r") as f:
            example_content = f.read()
        st.download_button(
            label="⬇️ Descargar example.fasta",
            data=example_content,
            file_name="example.fasta",
            mime="text/plain",
            use_container_width=True,
        )
    except FileNotFoundError:
        pass


# ── Validación de la secuencia ─────────────────────────────────────────────
sequence = None
if raw_fasta_text and raw_fasta_text.strip():
    try:
        sequence = clean_fasta(raw_fasta_text)
        valid, err_msg = validate_length(sequence)
        if not valid:
            st.error(f"❌ {err_msg}")
            sequence = None
        else:
            col_info1, col_info2, col_info3 = st.columns(3)
            with col_info1:
                st.metric("Longitud", f"{len(sequence)} aa")
            with col_info2:
                st.metric("Primeros 15 aa", sequence[:15])
            with col_info3:
                st.metric("Últimos 10 aa", f"...{sequence[-10:]}")
            st.success("✅ Secuencia válida y lista para predicción.")
    except ValueError as e:
        st.error(f"❌ Error al procesar FASTA: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# BOTÓN DE PREDICCIÓN
# ══════════════════════════════════════════════════════════════════════════════

st.divider()
run_button = st.button(
    "🚀 Iniciar Predicción",
    type="primary",
    disabled=(sequence is None),
    use_container_width=True,
)


if run_button and sequence:

    # ── Estado de cada predictor ──────────────────────────────────────────────
    st.subheader("② Ejecutando predictores...")
    status_container = st.container()

    abcpred_result = None
    bcepred_result = None
    iedb_result = None
    bepipred_result = None
    active_predictors = {}

    col1, col2 = st.columns(2)

    # ABCpred
    with col1:
        with st.spinner("🔄 ABCpred — Consultando servidor (scraping)..."):
            try:
                abcpred_result = run_abcpred(
                    sequence,
                    window_size=abc_window,
                    threshold=0.10,
                )
                if abcpred_result is not None and not abcpred_result.empty:
                    st.success(f"✅ **ABCpred**: {len(abcpred_result)} péptidos encontrados")
                    active_predictors["score_abcpred"] = True
                else:
                    st.warning("⚠️ **ABCpred**: sin resultados — se excluye del consenso")
                    active_predictors["score_abcpred"] = False
            except Exception as e:
                st.error(f"❌ **ABCpred** falló: {e}")
                active_predictors["score_abcpred"] = False

    # BCEpred
    with col1:
        with st.spinner("🔄 BCEpred — Consultando servidor (scraping)..."):
            try:
                bcepred_result = run_bcepred(
                    sequence,
                    property_name=bce_property,
                )
                if bcepred_result is not None and not bcepred_result.empty:
                    st.success(f"✅ **BCEpred**: {len(bcepred_result)} residuos con score")
                    active_predictors["score_bcepred"] = True
                else:
                    st.warning("⚠️ **BCEpred**: sin resultados — se excluye del consenso")
                    active_predictors["score_bcepred"] = False
            except Exception as e:
                st.error(f"❌ **BCEpred** falló: {e}")
                active_predictors["score_bcepred"] = False

    # IEDB
    with col2:
        with st.spinner(f"🔄 IEDB ({iedb_method}) — Consultando API..."):
            try:
                iedb_result = run_iedb(sequence, method=iedb_method)
                if iedb_result is not None and not iedb_result.empty:
                    st.success(f"✅ **IEDB**: {len(iedb_result)} posiciones con score")
                    active_predictors["score_iedb"] = True
                else:
                    st.warning("⚠️ **IEDB**: sin resultados — se excluye del consenso")
                    active_predictors["score_iedb"] = False
            except Exception as e:
                st.error(f"❌ **IEDB** falló: {e}")
                active_predictors["score_iedb"] = False

    # BepiPred-3.0 (API web DTU / fallback IEDB BepiPred-2.0)
    with col2:
        with st.spinner("🔄 BepiPred — Consultando servidor web DTU..."):
            try:
                bepipred_result = run_bepipred(sequence)
                if bepipred_result is not None and not bepipred_result.empty:
                    st.success(f"✅ **BepiPred**: {len(bepipred_result)} posiciones procesadas")
                    active_predictors["score_bepipred"] = True
                else:
                    st.warning("⚠️ **BepiPred**: sin respuesta del servidor — se excluye del consenso")
                    active_predictors["score_bepipred"] = False
            except Exception as e:
                st.error(f"❌ **BepiPred** falló: {e}")
                active_predictors["score_bepipred"] = False

    # Verificar que al menos un predictor tuvo resultados
    n_active = sum(1 for v in active_predictors.values() if v)
    if n_active == 0:
        st.error(
            "❌ Ningún predictor retornó resultados. "
            "Verifica tu conexión a internet y que la secuencia sea válida."
        )
        st.stop()

    if n_active < len(active_predictors):
        pred_names = {
            "score_abcpred": "ABCpred",
            "score_bepipred": "BepiPred-3.0",
            "score_iedb": "IEDB",
            "score_bcepred": "BCEpred",
        }
        activos = [pred_names[k] for k, v in active_predictors.items() if v]
        st.info(
            f"ℹ️ El consenso se calculará con **{n_active}** predictor(es) disponibles: "
            f"{', '.join(activos)}"
        )

    # ── Armonización ────────────────────────────────────────────────────────
    with st.spinner("⚙️ Construyendo DataFrame Maestro y alineando predictores..."):
        master = build_master_df(sequence)
        master = expand_abcpred(master, abcpred_result)
        master = merge_all_predictors(master, bepipred_result, iedb_result, bcepred_result)
        master = apply_consensus(master, thresholds, active_predictors)


    # ══════════════════════════════════════════════════════════════════════════
    # RESULTADOS
    # ══════════════════════════════════════════════════════════════════════════
    st.divider()
    st.header("③ Resultados")

    # ── Métricas resumen ─────────────────────────────────────────────────────
    n_total = len(master)
    n_epitopes = int(master["consensus"].sum())
    pct = (n_epitopes / n_total * 100) if n_total > 0 else 0
    epitope_regions = get_epitope_regions(master, min_length=int(min_epitope_len))

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Total de residuos", n_total)
    mc2.metric("Residuos epítopo", n_epitopes)
    mc3.metric("Cobertura", f"{pct:.1f}%")
    mc4.metric(f"Regiones ≥ {int(min_epitope_len)} aa", len(epitope_regions))

    # ── Gráfico interactivo ──────────────────────────────────────────────────
    st.subheader("📈 Superposición de Predictores y Zonas de Consenso")
    fig = _create_consensus_plot(master, thresholds, active_predictors)
    st.plotly_chart(fig, use_container_width=True)

    # ── Tabla de regiones epítopo ────────────────────────────────────────────
    st.subheader(f"🎯 Regiones Epítopo Identificadas (longitud ≥ {int(min_epitope_len)} aa)")
    if not epitope_regions.empty:
        st.dataframe(
            epitope_regions,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info(
            f"No se encontraron regiones continuas de consenso con longitud ≥ {int(min_epitope_len)} aa. "
            "Prueba reducir los umbrales desde el panel lateral o la longitud mínima."
        )

    # ── Tabla completa ───────────────────────────────────────────────────────
    with st.expander("📋 Ver tabla completa por residuo"):
        display_cols = [
            "position", "residue",
            "score_abcpred", "score_bepipred", "score_iedb", "score_bcepred",
            "consensus", "epitope_label",
        ]
        display_cols = [c for c in display_cols if c in master.columns]

        def highlight_epitope(val):
            if val == "EPÍTOPO":
                return "background-color: #d4edda; color: #155724; font-weight: bold"
            return ""

        fmt = {}
        for col in ["score_abcpred", "score_bepipred", "score_iedb", "score_bcepred"]:
            if col in master.columns:
                fmt[col] = "{:.3f}"

        styled = master[display_cols].style.format(fmt)
        if "epitope_label" in display_cols:
            try:
                # pandas >= 2.1 usa .map(), versiones anteriores usan .applymap()
                styled = styled.map(highlight_epitope, subset=["epitope_label"])
            except AttributeError:
                styled = styled.applymap(highlight_epitope, subset=["epitope_label"])

        st.dataframe(styled, use_container_width=True, hide_index=True)

    # ── Tablas individuales por predictor ────────────────────────────────────
    st.divider()
    st.header("④ Resultados por Predictor")
    st.markdown(
        "Consulta los resultados crudos de cada herramienta de predicción. "
        "Los scores están normalizados al rango **[0 – 1]**."
    )

    tab_abc, tab_bce, tab_iedb, tab_bp = st.tabs([
        "🔵 ABCpred", "🟢 BCEpred", "🟠 IEDB", "🔴 BepiPred-3.0"
    ])

    # ── ABCpred ──────────────────────────────────────────────────────────────
    with tab_abc:
        if abcpred_result is not None and not abcpred_result.empty:
            st.markdown(
                f"**{len(abcpred_result)} péptidos** predichos como epítopos "
                f"(ventana de {abc_window} aa)."
            )
            abc_display = abcpred_result.copy()
            abc_display.columns = ["Rank", "Secuencia", "Inicio", "Fin", "Score ABCpred"]
            st.dataframe(
                abc_display.style.format({"Score ABCpred": "{:.4f}"}),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("ℹ️ ABCpred no retornó resultados para esta secuencia.")

    # ── BCEpred ──────────────────────────────────────────────────────────────
    with tab_bce:
        if bcepred_result is not None and not bcepred_result.empty:
            st.markdown(f"**{len(bcepred_result)} residuos** evaluados por BCEpred.")
            bce_cols = ["position", "residue", "raw_score_bcepred", "score_bcepred"]
            bce_cols_present = [c for c in bce_cols if c in bcepred_result.columns]
            bce_display = bcepred_result[bce_cols_present].copy()
            bce_display.columns = (
                ["Posición", "Residuo", "Score Original", "Score Normalizado"]
                [: len(bce_cols_present)]
            )
            fmt_bce = {}
            if "Score Original" in bce_display.columns:
                fmt_bce["Score Original"] = "{:.4f}"
            if "Score Normalizado" in bce_display.columns:
                fmt_bce["Score Normalizado"] = "{:.4f}"
            styled_bce = bce_display.style.format(fmt_bce)
            if "Score Normalizado" in bce_display.columns:
                styled_bce = _gradient_style(styled_bce, "Score Normalizado", "YlOrRd")
            st.dataframe(styled_bce, use_container_width=True, hide_index=True)
        else:
            st.info("ℹ️ BCEpred no retornó resultados para esta secuencia.")

    # ── IEDB ─────────────────────────────────────────────────────────────────
    with tab_iedb:
        if iedb_result is not None and not iedb_result.empty:
            st.markdown(
                f"**{len(iedb_result)} posiciones** evaluadas por IEDB "
                f"(método: *{iedb_method}*)."
            )
            iedb_cols = ["position", "residue", "raw_score", "score_iedb"]
            iedb_cols_present = [c for c in iedb_cols if c in iedb_result.columns]
            iedb_display = iedb_result[iedb_cols_present].copy()
            iedb_display.columns = (
                ["Posición", "Residuo", "Score Original", "Score Normalizado"]
                [: len(iedb_cols_present)]
            )
            fmt_iedb = {}
            if "Score Original" in iedb_display.columns:
                fmt_iedb["Score Original"] = "{:.4f}"
            if "Score Normalizado" in iedb_display.columns:
                fmt_iedb["Score Normalizado"] = "{:.4f}"
            styled_iedb = iedb_display.style.format(fmt_iedb)
            if "Score Normalizado" in iedb_display.columns:
                styled_iedb = _gradient_style(styled_iedb, "Score Normalizado", "YlOrRd")
            st.dataframe(styled_iedb, use_container_width=True, hide_index=True)
        else:
            st.info("ℹ️ IEDB no retornó resultados para esta secuencia.")

    # ── BepiPred-3.0 ─────────────────────────────────────────────────────────
    with tab_bp:
        if bepipred_result is not None and not bepipred_result.empty:
            n_epitope_bp = (
                bepipred_result["label_bepipred"].str.contains("pítopo", na=False).sum()
                if "label_bepipred" in bepipred_result.columns else "N/A"
            )
            st.markdown(
                f"**{len(bepipred_result)} residuos** evaluados. "
                f"**{n_epitope_bp}** clasificados como Epítopo."
            )
            bp_cols = ["position", "residue", "score_bepipred", "label_bepipred"]
            bp_cols_present = [c for c in bp_cols if c in bepipred_result.columns]
            bp_display = bepipred_result[bp_cols_present].copy()
            bp_display.columns = (
                ["Posición", "Residuo", "Score BepiPred", "Clasificación"]
                [: len(bp_cols_present)]
            )

            def _highlight_bp(val):
                if isinstance(val, str) and "pítopo" in val and "No" not in val:
                    return "background-color: #d4edda; color: #155724; font-weight: bold"
                return ""

            styled_bp = bp_display.style.format(
                {"Score BepiPred": "{:.4f}"} if "Score BepiPred" in bp_display.columns else {}
            )
            if "Score BepiPred" in bp_display.columns:
                styled_bp = _gradient_style(styled_bp, "Score BepiPred", "YlOrRd")
            if "Clasificación" in bp_display.columns:
                try:
                    styled_bp = styled_bp.map(_highlight_bp, subset=["Clasificación"])
                except AttributeError:
                    styled_bp = styled_bp.applymap(_highlight_bp, subset=["Clasificación"])
            st.dataframe(styled_bp, use_container_width=True, hide_index=True)
        else:
            st.info("ℹ️ BepiPred-3.0 no está disponible (bp3 no instalado) o no retornó resultados.")

    # ── Exportar CSV ─────────────────────────────────────────────────────────
    st.divider()
    st.header("⑤ Exportar Reporte")

    csv_bytes = _prepare_csv(master)

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="⬇️ Descargar Reporte Completo (CSV)",
            data=csv_bytes,
            file_name="prediccion_epitopos.csv",
            mime="text/csv",
            use_container_width=True,
            type="primary",
        )
    with dl_col2:
        if not epitope_regions.empty:
            regions_csv = epitope_regions.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button(
                label="⬇️ Descargar Solo Regiones Epítopo (CSV)",
                data=regions_csv,
                file_name="regiones_epitopo.csv",
                mime="text/csv",
                use_container_width=True,
            )

    st.caption(
        "El CSV contiene el alineamiento completo por residuo con scores de todos los predictores "
        "y la columna de consenso."
    )

