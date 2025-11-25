# app/ui_upload.py
"""
Módulo de la Interfaz de Usuario para la Carga y Análisis de CVs.
... (resto de la descripción) ...
"""

import streamlit as st
from io import BytesIO
from pdfminer.high_level import extract_text
import docx
from app.utils_db import insert_cv_record, update_cv_score
from app.utils_general import (
    limpiar_texto, 
    extract_email, 
    extract_phone, 
    extract_name_and_skills, 
    DEFAULT_SKILLS_LIST,
    is_valid_cv  # <-- 1. Importar la nueva función de validación
)
from app.ml_model import load_model_and_vectorizer, predict_scores_per_areas

# ... (funciones read_pdf_bytesio y read_docx_bytesio sin cambios) ...
# ... (Puedes copiarlas desde tu archivo original si es necesario) ...

def read_pdf_bytesio(uploaded_file):
    """
    Lee un objeto de archivo en memoria (PDF) y extrae su texto.
    
    Args:
        uploaded_file (UploadedFile): El archivo subido desde Streamlit.
        
    Returns:
        str: El texto extraído, o un string vacío si falla.
    """
    try:
        # Lee el archivo en un buffer de bytes en memoria
        b = BytesIO(uploaded_file.read())
        # Extrae el texto usando pdfminer
        text = extract_text(b)
    except Exception as e:
        st.warning(f"Error leyendo PDF ({uploaded_file.name}): {e}")
        text = ""
    finally:
        try:
            # Resetea el puntero del archivo para que pueda ser leído de nuevo
            uploaded_file.seek(0)
        except Exception:
            pass
    return text or ""

def read_docx_bytesio(uploaded_file):
    """
    Lee un objeto de archivo en memoria (DOCX) y extrae su texto.
    
    Args:
        uploaded_file (UploadedFile): El archivo subido desde Streamlit.
        
    Returns:
        str: El texto extraído, o un string vacío si falla.
    """
    try:
        # Lee el archivo en un buffer de bytes en memoria
        b = BytesIO(uploaded_file.read())
        # Extrae el texto usando python-docx
        doc = docx.Document(b)
        text = "\n".join([p.text for p in doc.paragraphs])
    except Exception as e:
        st.warning(f"Error leyendo DOCX ({uploaded_file.name}): {e}")
        text = ""
    finally:
        try:
            # Resetea el puntero del archivo
            uploaded_file.seek(0)
        except Exception:
            pass
    return text or ""


def render_upload_section():
    """
    Renderiza la página "Subir y Analizar Hojas de Vida".
    
    Controla todo el flujo de ingesta de nuevos documentos, desde la
    carga, pasando por el parsing de NLP, hasta la predicción inicial de la IA.
    """
    # Título formal sin emojis
    st.subheader("Subir y Analizar Hojas de Vida")
    
    uploaded_files = st.file_uploader(
        "Sube uno o más CVs (PDF o DOCX)", 
        accept_multiple_files=True, 
        type=['pdf','docx']
    )
    
    # --- Carga del Modelo (Manejado con st.session_state) ---
    # (Esta sección no cambia)
    if "ml_model_cache" not in st.session_state:
        st.session_state.ml_model_cache = {
            "model": None, "vect": None, "meta": None, "loaded": False
        }

    if not st.session_state.ml_model_cache["loaded"]:
        with st.spinner("Cargando modelo de IA..."):
            model, vect, meta = load_model_and_vectorizer()
            st.session_state.ml_model_cache["model"] = model
            st.session_state.ml_model_cache["vect"] = vect
            st.session_state.ml_model_cache["meta"] = meta
            st.session_state.ml_model_cache["loaded"] = True
    else:
        model = st.session_state.ml_model_cache.get("model")
        vect = st.session_state.ml_model_cache.get("vect")
        meta = st.session_state.ml_model_cache.get("meta")
    
    
    # --- 2. Botón de Procesamiento y Lógica de Filtrado ---
    
    # El botón solo se puede presionar si hay archivos cargados
    if st.button("Procesar Archivos Cargados", disabled=(not uploaded_files)):
        
        if uploaded_files:
            processed_count = 0
            skipped_count = 0
            
            for uploaded_file in uploaded_files:
                with st.spinner(f"Procesando {uploaded_file.name}..."):
                    
                    # 1. Extracción de Texto
                    if uploaded_file.type == "application/pdf" or uploaded_file.name.lower().endswith(".pdf"):
                        text = read_pdf_bytesio(uploaded_file)
                    else:
                        text = read_docx_bytesio(uploaded_file)
                    
                    text = limpiar_texto(text)
                    
                    if not text:
                        st.error(f"No se pudo extraer texto de {uploaded_file.name}. Saltando archivo.")
                        skipped_count += 1
                        continue

                    # 2. Extracción de Entidades (NLP)
                    email = extract_email(text)
                    phone = extract_phone(text)
                    
                    # --- 3. Filtro de Validación de CV ---
                    # Comprobamos si es un CV ANTES de procesar lo demás
                    if not is_valid_cv(text, email, phone):
                        st.warning(f"'{uploaded_file.name}' no parece ser un CV válido (faltan email, teléfono o palabras clave). Se omitirá.")
                        skipped_count += 1
                        continue # Saltar al siguiente archivo
                    # --- Fin del Filtro ---

                    # Si pasó el filtro, continuamos extrayendo y guardando
                    name, skills = extract_name_and_skills(text, DEFAULT_SKILLS_LIST)
                    
                    if not name: # Fallback
                        name = uploaded_file.name.split('.')[0].replace('_', ' ').title()

                    # 4. Guardado Inicial en BD
                    cv_id = insert_cv_record(
                        uploaded_file.name, 
                        uploaded_file.name, 
                        text, 
                        name=name, 
                        email=email, 
                        phone=phone, 
                        skills=skills
                    )
                    
                    # 5. Predicción Inicial de la IA (si el modelo existe)
                    if model and vect and meta:
                        scores = predict_scores_per_areas(text, model, vect, meta)
                        if scores:
                            best_area, best_score = max(scores.items(), key=lambda kv: kv[1])
                            update_cv_score(cv_id, best_score, predicted_label=best_area)
                    
                    processed_count += 1
            
            # --- 4. Notificaciones de Éxito / Resumen ---
            if processed_count > 0:
                st.success(f"¡Proceso completado! Se guardaron {processed_count} CVs nuevos en la base de datos.")
            
            if skipped_count > 0:
                st.info(f"Se omitieron {skipped_count} archivos que no parecían ser CVs válidos o no se pudieron leer.")
            