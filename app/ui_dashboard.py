# app/ui_dashboard.py
"""
Módulo de la Interfaz de Usuario para el Dashboard de Rendimiento.

Muestra métricas clave y visualizaciones sobre el estado del sistema,
enfocándose en:
1.  El estado general del pipeline (Pendiente vs. Validado).
2.  La distribución de las predicciones de la IA.
3.  La precisión de la IA comparada con las validaciones humanas.
"""

import streamlit as st
import pandas as pd
from datetime import datetime
from app.utils_db import get_conn
from app.utils_general import safe_round
import plotly.express as px

def render_dashboard_section():
    """
    Renderiza la página "Dashboard / Análisis".
    
    Consulta la base de datos para obtener todos los CVs y genera
    3 gráficos principales usando Plotly para mostrar el
    rendimiento y estado del sistema de IA.
    """
    # Título formal sin emojis
    st.header("Dashboard: Rendimiento del Sistema IA")

    # Cargar todos los datos de CVs para el análisis
    conn = get_conn()
    cvs_df = pd.read_sql_query("SELECT * FROM cvs", conn)
    conn.close()

    if cvs_df.empty:
        # Mensaje de advertencia formal
        st.warning("No hay registros en la base de datos todavía.")
        return

    # =============================
    # MÉTRICAS PRINCIPALES
    # =============================
    total_cvs = len(cvs_df)
    total_validados = cvs_df["validated_label"].notna().sum()
    
    # --- Cálculo de Precisión de la IA ---
    # 1. Filtrar CVs relevantes:
    #    Solo nos importan los CVs que la IA predijo *Y* un humano validó/rechazó.
    df_comp = cvs_df[
        cvs_df["validation_source"].isin(["humano", "humano_rechazado"]) &
        cvs_df["predicted_label"].notna()
    ].copy()
    
    precision_ia = 0.0
    if not df_comp.empty:
        # 2. Comparar predicciones:
        #    'match' es True si la predicción de la IA fue igual a la validación humana.
        df_comp["match"] = df_comp["predicted_label"] == df_comp["validated_label"]
        # 3. Calcular el porcentaje
        precision_ia = (df_comp["match"].sum() / len(df_comp)) * 100

    # Mostrar métricas principales (títulos formales)
    col1, col2, col3 = st.columns(3)
    col1.metric("Total CVs Procesados", total_cvs)
    col2.metric("Total Validados", total_validados)
    col3.metric("Precisión IA vs Humano", f"{precision_ia:.1f}%")

    st.divider()

    # =============================
    # GRÁFICO 1: ESTADO DEL PIPELINE
    # =============================
    st.subheader("Gráfico 1: Estado del Pipeline de CVs")

    if "validation_source" not in cvs_df.columns:
        cvs_df["validation_source"] = None

    # Contar CVs por su estado actual
    counts = {
        "Validados por Humano": (cvs_df["validation_source"] == "humano").sum(),
        "Validados por IA": (cvs_df["validation_source"] == "ia").sum(),
        "Rechazados": (cvs_df["validation_source"] == "humano_rechazado").sum(),
        "Pendientes": cvs_df["validated_label"].isna().sum() + (cvs_df["validation_source"] == "").sum()
    }
    
    df_valid = pd.DataFrame(list(counts.items()), columns=["Estado", "Cantidad"])
    df_valid = df_valid[df_valid["Cantidad"] > 0] # Ocultar categorías con 0

    # Gráfico de Pastel (Pie chart)
    fig_pie = px.pie(
        df_valid,
        names="Estado",
        values="Cantidad",
        title="Distribución de Validaciones",
        color="Estado",
        color_discrete_map={ # Definir colores consistentes
            "Validados por Humano": "#4CAF50", # verde
            "Validados por IA": "#2196F3",     # azul
            "Rechazados": "#E91E63",           # rojo
            "Pendientes": "#9E9E9E",         # gris
        },
    )
    fig_pie.update_layout(legend_title="Fuente de Validación")
    st.plotly_chart(fig_pie, use_container_width=True)
    st.markdown("Este gráfico muestra cuántos CVs han sido revisados y por quién (o si están pendientes).")

    st.divider()
    
    # =============================
    # GRÁFICO 2: DISTRIBUCIÓN DE PREDICCIONES DE IA
    # =============================
    st.subheader("Gráfico 2: ¿Qué está prediciendo la IA?")
    
    if "predicted_label" in cvs_df and cvs_df["predicted_label"].notna().any():
        # Contar cuántas veces la IA predijo cada área
        area_counts = cvs_df["predicted_label"].value_counts().reset_index()
        area_counts.columns = ["Área", "Cantidad"]
        
        # Gráfico de Barras
        fig_bar = px.bar(
            area_counts,
            x="Área",
            y="Cantidad",
            title="Distribución de áreas predichas por la IA (Todos los CVs)",
            color="Área",
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        st.markdown("Esto ayuda a identificar si la IA tiene un 'sesgo' (predice un área demasiado) o si un área es simplemente más común.")
    else:
        st.info("Aún no hay predicciones de IA para mostrar.")

    st.divider()

    # =============================
    # GRÁFICO 3: ANÁLISIS DE PRECISIÓN DE IA
    # =============================
    st.subheader("Gráfico 3: ¿Qué tan precisa es la IA?")

    if precision_ia > 0:
        # Mostrar la métrica principal de nuevo
        st.metric("Precisión General (IA vs Humano)", f"{precision_ia:.1f}%")

        # --- Precisión por Área ---
        # Calcular el promedio de 'match' (aciertos) para cada área validada
        acc_area = (
            df_comp.groupby("validated_label")["match"]
            .mean()
            .reset_index()
            .sort_values("match", ascending=False)
        )
        acc_area["match"] *= 100 # Convertir a porcentaje
        
        fig_acc = px.bar(
            acc_area,
            x="validated_label",
            y="match",
            title="Precisión de la IA por Área (comparado con validación humana)",
            color="match",
            range_y=[0, 100],
            labels={"validated_label": "Área Validada (Humano)", "match": "Precisión IA (%)"},
        )
        st.plotly_chart(fig_acc, use_container_width=True)
        
        # --- Matriz de Confusión ---
        st.write("Matriz de Coincidencias (Dónde se equivoca la IA)")
        # Agrupar por (Validado, Predicho) y contar cuántos hay en cada par
        matrix_df = (
            df_comp.groupby(["validated_label", "predicted_label"])
            .size()
            .reset_index(name="count")
        )
        
        fig_matrix = px.density_heatmap(
            matrix_df,
            x="validated_label",
            y="predicted_label",
            z="count",
            color_continuous_scale="blues",
            title="Matriz: Validado por Humano (Eje X) vs. Predicho por IA (Eje Y)",
            labels={"validated_label": "Validación Humana", "predicted_label": "Predicción IA"}
        )
        st.plotly_chart(fig_matrix, use_container_width=True)
        st.markdown("Esto muestra exactamente dónde se confunde la IA. Por ejemplo, una celda en (X=Data Science, Y=Backend) significa que la IA predijo 'Backend' cuando en realidad era 'Data Science'.")

    else:
        st.info("Aún no hay suficientes validaciones humanas para calcular la precisión de la IA.")

    st.divider()

    # =============================
    # TABLA GENERAL Y EXPORTACIÓN
    # =============================
    st.subheader("Vista general de CVs")
    # Seleccionar columnas relevantes para mostrar
    cvs_df_display = cvs_df[
        ["id", "filename", "name", "predicted_label", "validated_label", "validation_source", "score", "created_at"]
    ].copy()
    cvs_df_display["score"] = cvs_df_display["score"].apply(safe_round)
    st.dataframe(cvs_df_display, use_container_width=True, height=400)

    # Botón de exportación (título formal)
    st.download_button(
        label="Exportar CSV completo",
        data=cvs_df.to_csv(index=False).encode("utf-8"),
        file_name=f"resumen_cvs_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
    )