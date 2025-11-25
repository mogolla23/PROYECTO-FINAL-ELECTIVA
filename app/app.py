# ==============================
# Definición de Rutas del Proyecto
# ==============================
import os
import sys

# Ajustar sys.path para importaciones modulares
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Asegurar que la carpeta 'app' sea un paquete
init_file = os.path.join(CURRENT_DIR, "__init__.py")
if not os.path.exists(init_file):
    with open(init_file, "w") as f:
        f.write("# auto-generated __init__.py\n")

import streamlit as st
from app.utils_db import init_db
from app.ui_upload import render_upload_section
# Se importan los módulos de UI correctos
from app.ui_review import render_review_section 
from app.ml_model import render_training_section
from app.ui_dashboard import render_dashboard_section

def main():
    """
    Función principal que ejecuta la aplicación Streamlit.
    
    Configura la página, inicializa la base de datos y maneja la navegación
    del menú lateral para renderizar la sección correspondiente.
    """
    st.set_page_config(page_title="Analizador de Hojas de Vida IA", layout="wide")
    # Título formal sin emojis
    st.title("Analizador de Hojas de Vida con IA")

    # Inicializar la BD (crea tablas si no existen)
    init_db()

    # --- Navegación ---
    # Títulos formales sin emojis
    menu = st.sidebar.radio("Navegación", [
        "Subir y Analizar CVs",
        "Revisión y Validación",
        "Entrenar IA",
        "Dashboard / Análisis"
    ])

    # --- Renderizado de Páginas ---
    if menu == "Subir y Analizar CVs":
        render_upload_section()
    elif menu == "Revisión y Validación":
        render_review_section()
    elif menu == "Entrenar IA":
        render_training_section()
    elif menu == "Dashboard / Análisis":
        render_dashboard_section()

if __name__ == "__main__":
    main()