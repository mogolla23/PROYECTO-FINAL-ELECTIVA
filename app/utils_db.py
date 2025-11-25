# app/utils_db.py
"""
Módulo de utilidades de Base de Datos.

Centraliza toda la interacción con la base de datos SQLite.
Define la estructura de las tablas y proporciona funciones CRUD
(Crear, Leer, Actualizar, Borrar) para la aplicación.

Arquitectura de la Base de Datos:
1.  Tabla 'cvs':
    Almacena el texto del CV, los metadatos extraídos (nombre, email) y
    el *estado* actual del CV (predicted_label vs. validated_label).
    Es la tabla principal de la aplicación.

2.  Tabla 'area_feedback':
    Actúa como un "log" de entrenamiento. Cada vez que un humano
    o la IA valida un CV, se registra aquí.
    Esta es la tabla que se lee durante el re-entrenamiento del modelo.
"""

import sqlite3
import os
from datetime import datetime

# --- Configuración de la Base de Datos ---

# Define la ruta de la BD un nivel "arriba" de la carpeta /app
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "cvs.db")
DB_PATH = os.path.abspath(DB_PATH)

def get_conn():
    """
    Establece y devuelve una conexión a la base de datos SQLite.
    
    Configurada con check_same_thread=False para compatibilidad con Streamlit
    y row_factory para acceder a los datos por nombre de columna (como un dict).
    
    Returns:
        sqlite3.Connection: Objeto de conexión a la BD.
    """
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """
    Inicializa la base de datos.
    
    Crea las tablas 'cvs' y 'area_feedback' si no existen.
    Esta función es segura de llamar múltiples veces al inicio de la app.
    """
    conn = get_conn()
    cur = conn.cursor()
    
    # --- Tabla Principal: CVs ---
    cur.execute("""
    CREATE TABLE IF NOT EXISTS cvs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT,
        filepath TEXT,
        text TEXT,
        name TEXT,
        email TEXT,
        phone TEXT,
        skills TEXT,
        score REAL,
        predicted_label TEXT,
        validated_label TEXT,
        validation_source TEXT,        
        created_at TEXT,
        validated_at TEXT
    )
    """)
    
    # --- Tabla de Feedback (para entrenamiento) ---
    cur.execute("""
    CREATE TABLE IF NOT EXISTS area_feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        cv_id INTEGER,
        area TEXT,
        score REAL,
        user TEXT,
        created_at TEXT
    )
    """)
    
    conn.commit()
    conn.close()

def insert_cv_record(filename, filepath, text, name="", email="", phone="", skills=""):
    """
    Inserta un nuevo registro de CV en la tabla 'cvs'.
    
    Se utiliza durante la carga inicial de un documento, después del parsing.
    
    Args:
        filename (str): Nombre del archivo original.
        filepath (str): Ruta (o placeholder) del archivo.
        text (str): Texto completo extraído del CV.
        name (str): Nombre extraído por spaCy (o fallback).
        email (str): Email extraído por regex.
        phone (str): Teléfono extraído por regex.
        skills (str): Habilidades extraídas.
        
    Returns:
        int: El ID (rowid) del CV recién insertado.
    """
    conn = get_conn(); cur = conn.cursor()
    cur.execute(
        "INSERT INTO cvs (filename, filepath, text, name, email, phone, skills, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (filename, filepath, text, name, email, phone, skills, datetime.utcnow().isoformat())
    )
    cv_id = cur.lastrowid
    conn.commit(); conn.close()
    return cv_id

def update_cv_score(cv_id, score, predicted_label=None):
    """
    Actualiza un CV con la predicción inicial de la IA.
    
    Se llama después de que 'insert_cv_record' es exitoso y el modelo
    ha generado una predicción.
    
    Args:
        cv_id (int): ID del CV a actualizar.
        score (float): El puntaje de confianza (0-100) de la IA.
        predicted_label (str, optional): El área que la IA predijo.
    """
    conn = get_conn(); cur = conn.cursor()
    cur.execute("UPDATE cvs SET score=? WHERE id=?", (float(score), cv_id))
    if predicted_label is not None:
        cur.execute("UPDATE cvs SET predicted_label=? WHERE id=?", (predicted_label, cv_id))
    conn.commit(); conn.close()

def insert_area_feedback(cv_id, area, score, user="manual"):
    """
    Inserta un registro en la tabla de feedback ('area_feedback').
    
    Este es el núcleo del "human-in-the-loop". Cada vez que un humano
    (o la IA automática) confirma, corrige o rechaza, se llama a esta función
    para registrar el evento para el futuro entrenamiento.
    
    Args:
        cv_id (int): ID del CV relacionado.
        area (str): El área que se está evaluando.
        score (float): El puntaje (100.0 para OK, 0.0 para error, 90.0 para IA).
        user (str): Quién generó el feedback ('humano', 'ia', 'humano_rechazado').
    """
    conn = get_conn(); cur = conn.cursor()
    cur.execute(
        "INSERT INTO area_feedback (cv_id, area, score, user, created_at) VALUES (?, ?, ?, ?, ?)",
        (cv_id, area, float(score), user, datetime.utcnow().isoformat())
    )
    conn.commit(); conn.close()

def fetch_all_cvs(limit=None, where_clause=""):
    """
    Función de ayuda para obtener todos los CVs (usada principalmente para debug/testing).
    
    Permite filtrar y limitar los resultados.
    
    Args:
        limit (int, optional): Limita el número de resultados.
        where_clause (str, optional): Una cláusula SQL WHERE (ej. "WHERE name = 'Juan'").
        
    Returns:
        list: Una lista de filas (diccionarios) de la BD.
    """
    conn = get_conn(); cur = conn.cursor()
    q = "SELECT id, filename, filepath, text, name, email, phone, skills, score, predicted_label, validated_label, validation_source, created_at FROM cvs "
    if where_clause:
        q += where_clause + " "
    q += "ORDER BY created_at DESC"
    if limit:
        q += f" LIMIT {int(limit)}"
    cur.execute(q)
    rows = cur.fetchall(); conn.close()
    return rows

def update_validation(cv_id, label, source):
    """
    Actualiza el "estado final" de un CV en la tabla 'cvs'.
    
    Marca un CV como 'validado' y registra quién lo hizo y cuándo.
    
    Args:
        cv_id (int): ID del CV a actualizar.
        label (str): La etiqueta de área final (ej. "Data Science", "No válido").
        source (str): La fuente de validación ('humano', 'ia', 'humano_rechazado').
    """
    conn = get_conn(); cur = conn.cursor()
    cur.execute("""
        UPDATE cvs
        SET validated_label = ?, validation_source = ?, validated_at = ?
        WHERE id = ?
    """, (label, source, datetime.utcnow().isoformat(), cv_id))
    conn.commit()
    conn.close()