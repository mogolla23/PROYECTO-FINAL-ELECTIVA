# app/utils_general.py
"""
Módulo de utilidades generales y procesamiento de texto (NLP).

Incluye funciones para:
1.  Limpiar y redondear datos.
2.  Cargar el modelo de NLP (spaCy) de forma eficiente.
3.  Extraer entidades (email, teléfono, nombre, habilidades) del texto.
"""

import re
import spacy
import streamlit as st

# --- Carga del Modelo NLP ---

@st.cache_resource
def load_nlp_model():
    """
    Carga y devuelve el modelo 'es_core_news_md' de spaCy. (Cambiado a 'md')
    
    Utiliza @st.cache_resource para asegurar que el modelo se cargue
    en memoria una sola vez al iniciar la aplicación, mejorando el rendimiento.
    
    Returns:
        spacy.lang.es.Spanish: El objeto del modelo de lenguaje spaCy.
    """
    try:
        # --- MODIFICADO ---
        # Cambiamos al modelo 'md' (mediano) para mejor precisión
        nlp = spacy.load("es_core_news_md")
    except IOError:
        # --- MODIFICADO ---
        st.error("Error: Modelo 'es_core_news_md' no encontrado. Ejecuta: python -m spacy download es_core_news_md")
        # Detener la app si el modelo esencial no puede cargarse
        st.stop()
    return nlp

# Cargar el modelo al importar el módulo
nlp = load_nlp_model()

# --- Funciones de Utilidad General ---

def safe_round(value, ndigits=2):
    """
    Redondea un valor de forma segura, devolviendo 0.0 si falla.
    
    Args:
        value (any): El valor a redondear (puede ser str, None, etc.).
        ndigits (int): Número de decimales.
        
    Returns:
        float: El valor redondeado o 0.0.
    """
    try:
        return round(float(value), ndigits)
    except (ValueError, TypeError):
        return 0.0

def limpiar_texto(valor):
    """
    Limpia un string de caracteres de control y normaliza espacios.
    
    Args:
        valor (any): El input, idealmente un string.
        
    Returns:
        str or any: El string limpio, o el valor original si no es string.
    """
    if isinstance(valor, str):
        # Eliminar caracteres de control (e.g., \x00, \x1f)
        valor = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', valor)
        # Normalizar saltos de línea, tabulaciones, etc., a un solo espacio
        valor = re.sub(r'[\r\t\n]+', ' ', valor)
        return valor.strip()
    return valor

# --- Funciones de Extracción de Entidades (NLP) ---

def extract_email(text):
    """
    Extrae la primera dirección de email de un texto usando Regex.
    
    Args:
        text (str): El texto completo del CV.
        
    Returns:
        str: El primer email encontrado, o un string vacío.
    """
    # Regex robusto para emails
    match = re.search(r'[\w.+-]+@[\w-]+\.[\w.-]+', text)
    return match.group(0) if match else ""

def extract_phone(text):
    """
    Extrae el primer número de teléfono de un texto usando Regex simple.
    
    Args:
        text (str): El texto completo del CV.
        
    Returns:
        str: El primer teléfono encontrado, o un string vacío.
    """
    # Regex que busca secuencias de 9 a 15 dígitos, opcionalmente con +, -, ( ) o espacios
    match = re.search(r'(\+?\d[ \-()]?){8,15}\d', text)
    return match.group(0) if match else ""

def extract_name_and_skills(text, skills_list):
    """
    Extrae el nombre (usando NER de spaCy) y filtra habilidades (usando Regex).
    
    Args:
        text (str): El texto completo del CV.
        skills_list (list): Una lista de habilidades a buscar.
        
    Returns:
        tuple (str, str): 
            - El nombre encontrado (o un fallback).
            - Un string de habilidades encontradas, separadas por comas.
    """
    if not nlp:
        return "Nombre Desconocido", ""
    
    doc = nlp(text)
    
    # --- 1. Lógica de Extracción de Nombre (Mejorada) ---
    name = ""
    found_names = []
    
    for ent in doc.ents:
        # Solo nos interesan las entidades 'PER' (Persona) y con una longitud razonable
        if ent.label_ == "PER" and len(ent.text) < 30:
            found_names.append(ent.text.strip())
            
    if found_names:
        # Damos prioridad a los nombres de varias palabras (ej. "Juan Pérez")
        multi_word_names = [n for n in found_names if len(n.split()) > 1]
        
        if multi_word_names:
            name = multi_word_names[0] # Usamos el primer nombre completo encontrado
        else:
            name = found_names[0] # Fallback: usamos el primer nombre, aunque sea de una sola palabra
    
    # --- Fin de la Lógica Mejorada ---
    
    # 2. Extraer Habilidades (con búsqueda de palabra completa)
    found_skills = set()
    text_lower = text.lower() # Convertir el texto a minúsculas una sola vez
    
    for skill in skills_list:
        # Busca la palabra exacta (con límites de palabra \b)
        # para evitar que "React" coincida con "Reactivo" o "Java" con "Javascript".
        if re.search(r'\b' + re.escape(skill.lower()) + r'\b', text_lower):
             found_skills.add(skill)
            
    skills_str = ", ".join(list(found_skills))
    
    return name, skills_str

# --- 4. Filtro de Validación de CV (Añadido en la modificación anterior) ---

def is_valid_cv(text, email, phone):
    """
    Valida si un texto parece ser un CV usando heurísticas simples.
    
    Comprueba:
    1. Si se encontró un email o un teléfono (señal fuerte).
    2. Si contiene palabras clave comunes de un CV (en español).
    
    Args:
        text (str): Texto completo del CV.
        email (str): Email extraído.
        phone (str): Teléfono extraído.
        
    Returns:
        bool: True si parece ser un CV, False en caso contrario.
    """
    # 1. Señal fuerte: Presencia de datos de contacto
    if email or phone:
        return True
    
    # 2. Señal débil: Palabras clave (case-insensitive)
    if not text:
        return False
        
    text_lower = text.lower()
    # Usamos \u00F3 para 'ó' y \u00E9 para 'é' para compatibilidad
    cv_keywords_regex = r'(experiencia laboral|historial laboral|educaci\u00F3n|formaci\u00F3n acad\u00E9mica|perfil profesional|habilidades|competencias|referencias)'
    
    if re.search(cv_keywords_regex, text_lower):
        return True
            
    return False

# Lista de habilidades (skills) por defecto.
# En un proyecto más grande, esto podría cargarse desde la BD.
# Nota: Se usan mayúsculas para un display más profesional.
DEFAULT_SKILLS_LIST = [
    "Python", "Java", "React", "Angular", "Vue", "SQL", "MongoDB", "Docker", 
    "Kubernetes", "AWS", "Azure", "Pentesting", "SEO", "SEM", "Scrum", "Agile",
    "Pandas", "NumPy", "TensorFlow", "PyTorch", "Node.js", "Django", "Flask",
    "Spring Boot", "HTML5", "CSS3", "TypeScript", "Jenkins", "Terraform", "Linux",
    "Contabilidad", "SAP", "Nómina", "Reclutamiento", "Google Analytics",
    "Power BI", "Tableau", "C#", ".NET", "Git"
]