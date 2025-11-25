# app/ui_review.py
"""
Módulo de la Interfaz de Usuario para la Revisión y Validación.

Esta es la página central del "Human-in-the-Loop".
Permite a los usuarios:
1.  Validar automáticamente todos los CVs pendientes usando la IA.
2.  Buscar, filtrar y revisar CVs manualmente.
3.  Proporcionar el feedback (Aceptar, Corregir, Rechazar) que
    se usará para el re-entrenamiento.
"""

import streamlit as st
import pandas as pd
from app.utils_db import get_conn, update_validation, insert_area_feedback
from app.utils_general import safe_round
from app.ml_model import AREAS_MASTER, load_model_and_vectorizer, predict_scores_per_areas

def auto_validate_all_with_ia():
    """
    Ejecuta la validación automática por IA sobre TODOS los CVs pendientes.
    
    Esta función es llamada por el botón "Ejecutar validación automática".
    Toma la mejor predicción de la IA y la guarda como la validación final.
    """
    st.info("Iniciando proceso de validación automática por IA...")
    
    # 1. Cargar el modelo desde la caché de sesión
    if "ml_model_cache" not in st.session_state or not st.session_state.ml_model_cache.get("model"):
        model, vect, meta = load_model_and_vectorizer()
        if not model:
            st.error("No se pudo cargar el modelo de IA. Abortando.")
            return
        # Guardar en caché para la próxima vez
        st.session_state.ml_model_cache = {"model": model, "vect": vect, "meta": meta, "loaded": True}
    else:
        model = st.session_state.ml_model_cache["model"]
        vect = st.session_state.ml_model_cache["vect"]
        meta = st.session_state.ml_model_cache["meta"]

    # 2. Buscar CVs pendientes (aquellos sin etiqueta validada)
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT id, text FROM cvs WHERE validated_label IS NULL OR validated_label = ''")
    rows = cur.fetchall()
    conn.close()

    if not rows:
        st.warning("No hay CVs pendientes para validar.")
        return

    progress_bar = st.progress(0.0, text="Iniciando validación...")
    total_rows = len(rows)
    count = 0

    with st.spinner(f"Validando {total_rows} CVs con la IA..."):
        for i, row in enumerate(rows):
            cv_id, text = row
            
            # 3. Predecir
            scores = predict_scores_per_areas(text, model, vect, meta)
            if not scores:
                continue
                
            best_area, best_score = max(scores.items(), key=lambda kv: kv[1])

            # 4. Actualizar la validación en la BD
            # Se marca la fuente como 'ia'
            update_validation(cv_id, best_area, "ia")
            
            # Se registra un feedback (score 90.0) para coherencia en la tabla de feedback
            insert_area_feedback(cv_id, best_area, 90.0, user="ia")
            count += 1
            progress_bar.progress((i + 1) / total_rows, text=f"Procesando {i+1}/{total_rows}")

    st.success(f"¡Proceso completado! Se validaron automáticamente {count} CVs.")

def render_review_section():
    """
    Renderiza la página "Revisión y Validación".
    
    Muestra las métricas, el botón de auto-validación y la
    lista paginada de CVs para la revisión manual.
    """
    # Título formal sin emojis
    st.header("Revisión y Validación Humana")
    st.info(
        "Aquí puedes entrenar la IA desde cero o validar sus predicciones. "
        "Usa el desplegable para asignar la etiqueta correcta o 'Aceptar' la sugerencia de la IA."
    )

    # =============================
    # Resumen de estado
    # =============================
    conn = get_conn()
    df = pd.read_sql_query("SELECT id, validated_label, validation_source FROM cvs", conn)
    conn.close()

    total = len(df)
    no_validados = df["validated_label"].isna().sum()
    val_humano = (df["validation_source"] == "humano").sum()
    val_ia = (df["validation_source"] == "ia").sum()
    rechazados = (df["validation_source"] == "humano_rechazado").sum()
    
    # Métricas con títulos formales
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total CVs", total)
    col2.metric("Sin validar", no_validados)
    col3.metric("Validados (Humano)", val_humano)
    col4.metric("Validados (IA)", val_ia)
    col5.metric("Rechazados", rechazados)
    st.divider()

    # =============================
    # Botón de Auto-Validación
    # =============================
    st.subheader("Validación Automática")
    # Botón con título formal
    if st.button("Ejecutar validación automática de IA en todos los CVs pendientes"):
        auto_validate_all_with_ia()
        st.rerun() # Recargar la página para ver los cambios
    
    st.divider()

    # =============================
    # Filtro y Búsqueda Manual
    # =============================
    st.subheader("Validación Manual")
    col_search, col_filter = st.columns(2)
    with col_search:
        keyword = st.text_input("Buscar por palabra clave (deja vacío para ver todos):")
    
    with col_filter:
        filtro = st.radio(
            "Filtrar documentos:",
            ["No validados", "Validados", "Todos"],
            horizontal=True,
            index=0 if not keyword else 2
        )

    # =============================
    # Lógica de Consulta SQL (Paginación)
    # =============================
    params = []
    if filtro == "No validados":
        where_clause = "WHERE (validated_label IS NULL OR validated_label = '')"
    elif filtro == "Validados":
        where_clause = "WHERE (validated_label IS NOT NULL AND validated_label != '')"
    else: # "Todos"
        where_clause = "WHERE 1=1"
        
    if keyword:
        k = f"%{keyword}%"
        where_clause += " AND (name LIKE ? OR skills LIKE ? OR text LIKE ?)"
        params.extend([k, k, k])

    conn = get_conn()
    cur = conn.cursor()
    
    # Contar total de filas para la paginación
    cur.execute(f"SELECT COUNT(id) FROM cvs {where_clause}", tuple(params))
    total_rows = cur.fetchone()[0]

    if total_rows == 0:
        st.warning("No se encontraron hojas de vida que coincidan con los filtros seleccionados.")
        conn.close()
        return

    # --- Lógica de Paginación ---
    PAGE_SIZE = 8
    total_pages = (total_rows + PAGE_SIZE - 1) // PAGE_SIZE
    
    # Inicializar estado de sesión para paginación
    if "review_page" not in st.session_state: st.session_state.review_page = 1
    if "review_filters" not in st.session_state: st.session_state.review_filters = (keyword, filtro)
    
    # Resetear página si los filtros cambian
    if st.session_state.review_filters != (keyword, filtro):
        st.session_state.review_page = 1
        st.session_state.review_filters = (keyword, filtro)

    colp1, colp2, colp3 = st.columns([1, 3, 1])
    if colp1.button("Anterior", disabled=(st.session_state.review_page <= 1)):
        st.session_state.review_page -= 1
        st.rerun()
    if colp3.button("Siguiente", disabled=(st.session_state.review_page >= total_pages)):
        st.session_state.review_page += 1
        st.rerun()
    colp2.markdown(f"<div style='text-align:center;'>Página {st.session_state.review_page} / {total_pages}</div>", unsafe_allow_html=True)

    # Calcular offset para la consulta SQL
    start = (st.session_state.review_page - 1) * PAGE_SIZE
    
    # Consulta final con LIMIT y OFFSET
    cur.execute(f"""
        SELECT id, name, filename, skills, predicted_label, score, validated_label, validation_source, text
        FROM cvs {where_clause} ORDER BY created_at DESC LIMIT ? OFFSET ?
    """, tuple(params + [PAGE_SIZE, start]))
    
    rows = cur.fetchall()
    conn.close()

    # =============================
    # Renderizado de CVs para Revisión
    # =============================
    for row in rows:
        cv_id, name, filename, skills, predicted_label, score, validated_label, validation_source, text = row
        
        # Determinar estado e icono (formal)
        if validated_label:
            if validation_source == "humano": icono = "[H]" # Humano
            elif validation_source == "ia": icono = "[IA]" # IA
            else: icono = "[R]" # Rechazado
            estado = f"Validado ({validated_label})"
        else:
            estado = "Pendiente"
            icono = "[P]" # Pendiente
            
        expander_title = (
            f"{icono} {name or filename} — "
            f"Área IA: {predicted_label or 'Sin área'} — "
            f"Score: {safe_round(score)}% — "
            f"Estado: {estado}"
        )

        ia_prediction_available = predicted_label and predicted_label in AREAS_MASTER

        with st.expander(expander_title):
            
            st.text_area(
                "Texto del CV (resumen)",
                text[:800] + ("..." if len(text) > 800 else ""),
                height=150,
                key=f"txt_{cv_id}"
            )

            # Si el CV ya fue validado (estamos en el filtro "Validados"), solo mostrar info
            if filtro == "Validados":
                st.info(f"Este CV fue validado como '{validated_label}' por fuente: {validation_source}")
                continue

            # --- Lógica Híbrida de Feedback (Solo para CVs 'No validados') ---

            # 1. Botón de Aceptar (si la IA hizo una predicción)
            if ia_prediction_available:
                if st.button(f"Aceptar Predicción ({predicted_label})", key=f"ok_{cv_id}"):
                    update_validation(cv_id, predicted_label, "humano")
                    insert_area_feedback(cv_id, predicted_label, 100.0, user="humano")
                    st.success(f"CV {cv_id} validado como '{predicted_label}'.")
                    st.rerun()
            
            st.markdown("---")
            st.write("**Entrenamiento / Corrección Manual:**")

            # 2. Desplegable de corrección
            area_sel = st.selectbox(
                f"Selecciona el área correcta (CV {cv_id})",
                options=["(selecciona un área)"] + AREAS_MASTER,
                index=0,
                key=f"area_sel_{cv_id}"
            )

            col1_corr, col2_corr = st.columns(2)
            
            with col1_corr:
                # 3. Botón de Confirmar Manual
                is_disabled = (area_sel == "(selecciona un área)")
                if st.button(f"Confirmar área manual", key=f"manual_{cv_id}", disabled=is_disabled):
                    
                    update_validation(cv_id, area_sel, "humano")
                    insert_area_feedback(cv_id, area_sel, 100.0, user="humano")
                    
                    # Si la IA hizo una predicción y fue errónea, la penalizamos
                    if ia_prediction_available and predicted_label != area_sel:
                         insert_area_feedback(cv_id, predicted_label, 0.0, user="humano")
                         
                    st.success(f"CV {cv_id} validado manualmente como '{area_sel}'.")
                    st.rerun()

            with col2_corr:
                # 4. Botón de Rechazar CV
                if st.button(f"Rechazar CV (No válido)", key=f"no_{cv_id}"):
                    update_validation(cv_id, "No válido", "humano_rechazado")
                    # Registramos el feedback negativo
                    insert_area_feedback(cv_id, "No válido", 0.0, user="humano")
                    
                    # Si la IA predijo algo, también lo penalizamos
                    if ia_prediction_available:
                         insert_area_feedback(cv_id, predicted_label, 0.0, user="humano")
                         
                    st.error(f"CV {cv_id} marcado como no válido.")
                    st.rerun()