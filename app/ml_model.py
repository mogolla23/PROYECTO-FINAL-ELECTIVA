# app/ml_model.py
"""
Módulo del Modelo de Inteligencia Artificial (El Cerebro).

Este es el módulo más importante del proyecto. Contiene:
1.  La definición de la arquitectura de la red neuronal (PyTorch).
2.  El Dataset personalizado para cargar datos en PyTorch.
3.  La función de entrenamiento (el ciclo MLOps) que aprende del feedback.
4.  Las funciones de carga y predicción (inferencia).
5.  La interfaz de usuario (UI) para la página "Entrenar IA" de Streamlit.
"""

import os
import joblib
import random
import math
import numpy as np
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Importar funciones de la BD necesarias
from app.utils_db import get_conn, insert_area_feedback, update_validation
from app.utils_general import safe_round

# ============================
# 1. Paths y Configuración
# ============================
# Ubicación de los modelos guardados (los "artefactos" de MLOps)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)
VECT_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib") # El vectorizador
MODEL_PATH = os.path.join(MODELS_DIR, "pytorch_cv_model.pt")  # El modelo
META_PATH = os.path.join(MODELS_DIR, "meta_joblib.joblib")   # Metadatos

# ============================
# 2. Áreas Oficiales del Proyecto
# ============================
# El modelo solo puede predecir estas 10 áreas.
AREAS_MASTER = [
    "Data Science",
    "Desarrollo Backend",
    "Desarrollo Frontend",
    "DevOps",
    "Ciberseguridad",
    "Soporte IT",
    "Finanzas",
    "Recursos Humanos",
    "Marketing Digital",
    "Gestión de Proyectos"
]

# ============================
# 3. Componente 1: Arquitectura del Modelo (El Cerebro)
# ============================
class SimpleMLPMulti(nn.Module):
    """
    Define la arquitectura de la Red Neuronal (Perceptrón Multicapa).
    
    Esta es una red "feed-forward" simple con capas de entrada, ocultas y de salida.
    Es un clasificador Multi-Clase: toma un vector de CV y devuelve
    un "logit" (un puntaje crudo) para cada una de las 10 áreas.
    """
    def __init__(self, input_dim, output_dim, hidden1=256, hidden2=128):
        """
        Inicializa las capas de la red.
        
        Args:
            input_dim (int): Nro. de features del TF-IDF (ej. 20000 palabras).
            output_dim (int): Nro. de clases de salida (10 áreas).
            hidden1 (int): Neuronas en la primera capa oculta.
            hidden2 (int): Neuronas en la segunda capa oculta.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1), # Capa de entrada
            nn.ReLU(),                     # Función de activación
            nn.Dropout(0.2),               # Regularización (evita sobreajuste)
            nn.Linear(hidden1, hidden2),   # Capa oculta 1
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden2, output_dim) # Capa de salida (devuelve logits)
        )
        # NOTA: No hay Sigmoid/Softmax aquí. CrossEntropyLoss lo maneja.

    def forward(self, x):
        """
        Define el paso hacia adelante (predicción).
        
        Args:
            x (torch.Tensor): El tensor de entrada (vector TF-IDF).
            
        Returns:
            torch.Tensor: Los logits de salida (10 valores crudos).
        """
        return self.net(x)

# ============================
# 4. Componente 2: El Dataset de PyTorch
# ============================
class DenseDataset(Dataset):
    """
    Dataset personalizado para cargar los vectores TF-IDF en PyTorch.
    
    PyTorch requiere esta clase "wrapper" para manejar eficientemente
    los lotes de datos (batches) durante el entrenamiento.
    """
    def __init__(self, X, y):
        """
        Args:
            X (np.array): Matriz de features TF-IDF (float32).
            y (np.array): Array de etiquetas/índices (int64).
        """
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64) # CrossEntropy espera índices (0, 1, 2...)

    def __len__(self):
        """Devuelve el tamaño total del dataset."""
        return self.X.shape[0]

    def __getitem__(self, idx):
        """
        Devuelve un único ejemplo (X, y) del dataset.
        
        Args:
            idx (int): El índice del ítem a obtener.
            
        Returns:
            tuple: (torch.Tensor, torch.Tensor)
                   (El vector X, La etiqueta Y como índice)
        """
        return torch.from_numpy(self.X[idx]), torch.tensor(self.y[idx], dtype=torch.long)

# ==========================================================
# 5. Componente 3: La Función de Entrenamiento (El MLOps)
# ==========================================================
def train_nn_multi_from_feedback(
    areas=AREAS_MASTER,
    test_size=0.2,
    random_state=42,
    batch_size=16,
    epochs=12,
    lr=1e-3,
    max_features=8000
):
    """
    Orquesta el ciclo completo de MLOps (Human-in-the-Loop).
    
    1.  Carga el feedback "limpio" (user='humano', score=100) de la BD.
    2.  Prepara los datos (Textos X, Etiquetas Y).
    3.  Vectoriza los textos (TF-IDF).
    4.  Equilibra las clases (Class Weights) para manejar datos desbalanceados.
    5.  Entrena el modelo de PyTorch usando CrossEntropyLoss.
    6.  Guarda los artefactos (modelo .pt y vectorizador .joblib) en el disco.
    
    Args:
        areas (list): La lista maestra de áreas (10 clases).
        test_size (float): Porcentaje de datos para validación (ej. 0.2 = 20%).
        random_state (int): Semilla para reproducibilidad.
        batch_size (int): Tamaño del lote para el entrenamiento.
        epochs (int): Número de pasadas completas sobre los datos.
        lr (float): Tasa de aprendizaje (Learning Rate) del optimizador.
        max_features (int): Tamaño del vocabulario del TF-IDF.
        
    Returns:
        tuple: (model, vect, meta) - Los artefactos recién entrenados.
    """
    
    # --- 1. Cargar Datos de Feedback ---
    conn = get_conn()
    cur = conn.cursor()
    # Buscamos solo el feedback validado por humanos como "correcto"
    cur.execute("SELECT cv_id, area, score FROM area_feedback WHERE user='humano'")
    rows = cur.fetchall()
    conn.close()

    if not rows:
        raise ValueError("No hay feedback humano registrado. Valida manualmente algunos CVs antes de entrenar.")

    grouped = {}
    for r in rows:
        cv_id = r["cv_id"]
        area = r["area"]
        score = float(r["score"])
        # Solo nos importa el feedback positivo (score 100) para la etiqueta "verdadera"
        if area in areas and score >= 100.0:
             grouped[cv_id] = area # Guardamos la etiqueta "verdadera"

    if len(grouped) < 6:
        raise ValueError(f"Pocos CVs válidos (con score 100) para entrenamiento: {len(grouped)}. Necesitas al menos 6.")

    cv_ids = list(grouped.keys())

    # --- 2. Preparar Datos (X, Y) ---
    conn = get_conn()
    cur = conn.cursor()
    X_texts, Y = [], []
    for cv_id in cv_ids:
        cur.execute("SELECT text FROM cvs WHERE id=?", (cv_id,))
        rr = cur.fetchone()
        text = rr["text"] if rr else ""
        X_texts.append(text)
        
        # 'Y' es ahora una lista de ÍNDICES (0 para Data Science, 1 para Backend, etc.)
        true_area = grouped[cv_id]
        Y.append(areas.index(true_area))
        
    conn.close()
    Y = np.array(Y, dtype=np.int64) # Convertir a array de NumPy

    # Mostrar la distribución de datos (clave para el usuario)
    st.write("Distribución de ejemplos por área (entrenamiento):")
    distrib = {area: np.count_nonzero(Y == i) for i, area in enumerate(areas)}
    st.dataframe(pd.DataFrame(distrib.items(), columns=["Área", "Ejemplos"]))

    # --- 3. Vectorización (TF-IDF) ---
    # Convierte el texto "hola mundo" en un vector [0.5, 0.0, 0.8, ...]
    stopwords = [
        'de', 'la', 'que', 'el', 'en', 'y', 'a', 'los', 'del', 'se', 'las', 'por', 'un', 'para', 'con',
        'no', 'una', 'su', 'al', 'lo', 'como', 'más', 'pero', 'sus', 'le', 'ya', 'o', 'este', 'sí', 'porque'
    ]
    vect = TfidfVectorizer(
        max_features=max_features, # Limita el vocabulario a las N palabras más comunes
        ngram_range=(1, 2),       # Considera palabras solas ("python") y bigramas ("data science")
        min_df=2,                 # Ignora palabras que aparecen en menos de 2 CVs
        sublinear_tf=True,        # Aplica escalado logarítmico
        stop_words=stopwords
    )
    X_sparse = vect.fit_transform(X_texts)
    X = X_sparse.toarray().astype(np.float32) # Convertir a matriz densa para PyTorch
    input_dim = X.shape[1]
    output_dim = len(areas)

    # --- 4. Balance de Clases ---
    # Si tenemos 50 CVs de "Backend" y solo 5 de "Finanzas",
    # este peso le dice al modelo: "presta 10 veces más atención
    # a los errores que cometas en Finanzas".
    class_weights = np.zeros(output_dim)
    counts = np.bincount(Y, minlength=output_dim) # Contar cuántos CVs hay de cada clase
    total = Y.shape[0]
    for i, c in enumerate(counts):
        class_weights[i] = total / (c + 1e-6) # (Evita división por cero)
    
    # Normalizar pesos y convertir a Tensor
    class_weights_tensor = torch.tensor(class_weights / class_weights.sum(), dtype=torch.float32)

    # --- 5. Entrenamiento del Modelo (PyTorch) ---
    # 'stratify=Y' asegura que el set de validación tenga la misma
    # proporción de clases que el set de entrenamiento. Vital para datos desbalanceados.
    X_train, X_val, y_train, y_val = train_test_split(X, Y, test_size=test_size, random_state=random_state, stratify=Y)
    
    train_loader = DataLoader(DenseDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(DenseDataset(X_val, y_val), batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleMLPMulti(input_dim, output_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Esta es la función de pérdida para clasificación Multi-Clase.
    # Es la elección correcta para "elegir 1 de 10".
    # Combina Softmax y NLLLoss en una sola clase, y acepta los pesos.
    loss_fn = nn.CrossEntropyLoss(weight=class_weights_tensor.to(device))

    st.write("Iniciando entrenamiento (Multi-Clase)...")
    status_text = st.empty()
    progress_bar = st.progress(0)
    chart_placeholder = st.empty()
    history = []
    best_val_loss = float("inf")

    # Bucle de entrenamiento por épocas
    for ep in range(1, epochs + 1):
        model.train() # Poner modelo en modo entrenamiento
        total_train_loss = 0.0
        for xb, yb in train_loader: # Iterar sobre lotes (batches)
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb)       # 1. Predecir (logits)
            loss = loss_fn(preds, yb) # 2. Calcular pérdida
            opt.zero_grad()         # 3. Limpiar gradientes
            loss.backward()         # 4. Retropropagar (calcular gradientes)
            opt.step()              # 5. Actualizar pesos del modelo
            total_train_loss += loss.item() * xb.size(0)
        avg_train_loss = total_train_loss / len(train_loader.dataset)

        # Bucle de Validación
        model.eval() # Poner modelo en modo evaluación (desactiva Dropout)
        total_val_loss = 0.0
        total_correct = 0
        with torch.no_grad(): # No calcular gradientes (más rápido)
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb)
                total_val_loss += loss_fn(preds, yb).item() * xb.size(0)
                
                # Calcular precisión
                pred_labels = torch.argmax(preds, dim=1) # Elige el índice con el logit más alto
                total_correct += (pred_labels == yb).sum().item()

        avg_val_loss = total_val_loss / len(val_loader.dataset)
        val_accuracy = total_correct / len(val_loader.dataset)

        # Actualizar UI en vivo
        status_text.text(
            f"[Época {ep}/{epochs}] "
            f"Pérdida (train): {avg_train_loss:.4f} | "
            f"Pérdida (val): {avg_val_loss:.4f} | "
            f"Precisión (val): {val_accuracy:.2%}"
        )
        progress_bar.progress(ep / epochs)
        history.append({
            "epoch": ep,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "val_accuracy": val_accuracy
        })
        history_df = pd.DataFrame(history).set_index("epoch")
        chart_placeholder.line_chart(history_df)

        # Guardar el mejor modelo (basado en la pérdida de validación)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(
                {"state_dict": model.state_dict(), "input_dim": input_dim, "output_dim": output_dim},
                MODEL_PATH,
            )

    # --- 6. Guardado Final de Artefactos ---
    joblib.dump(vect, VECT_PATH) # Guardar el vectorizador
    joblib.dump({"areas": areas, "max_features": input_dim}, META_PATH) # Guardar metadatos

    st.success(f"Entrenamiento completado. Mejor pérdida de validación: {best_val_loss:.4f}")
    
    return model, vect, {"areas": areas, "max_features": input_dim}


# ============================
# 6. Componente 4: Carga y Predicción
# ============================
def load_model_and_vectorizer():
    """
    Carga los artefactos del modelo (vectorizador y pesos de PyTorch)
    desde el disco.
    
    Returns:
        tuple: (model, vectorizer, meta) o (None, None, None) si falla.
    """
    if not (os.path.exists(VECT_PATH) and os.path.exists(MODEL_PATH) and os.path.exists(META_PATH)):
        return None, None, None
    try:
        vect = joblib.load(VECT_PATH)
        meta = joblib.load(META_PATH)
        checkpoint = torch.load(MODEL_PATH, map_location="cpu") # Cargar en CPU
        
        input_dim = checkpoint.get("input_dim")
        if not input_dim: # Fallback para modelos antiguos
            input_dim = len(vect.get_feature_names_out())
            
        output_dim = checkpoint.get("output_dim")
        if not output_dim: # Fallback para modelos antiguos
            output_dim = len(meta["areas"])

        model = SimpleMLPMulti(input_dim, output_dim)
        
        if "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint) # Compatibilidad con modelos antiguos
            
        model.eval() # Poner modelo en modo evaluación (importante)
        return model, vect, meta
    except Exception as e:
        st.error(f"Error al cargar el modelo: {e}. Puede que necesites re-entrenar.")
        return None, None, None


def predict_scores_per_areas(text, model, vectorizer, meta):
    """
    Toma un texto de CV y devuelve un diccionario de scores (0-100)
    para cada área.
    
    Args:
        text (str): El texto del CV a predecir.
        model (nn.Module): El modelo de PyTorch cargado.
        vectorizer (TfidfVectorizer): El vectorizador TF-IDF cargado.
        meta (dict): Los metadatos del modelo.
        
    Returns:
        dict: Un diccionario ej. {"Data Science": 80.5, "Backend": 10.2, ...}
    """
    if model is None or vectorizer is None or meta is None:
        return {}
    
    try:
        # 1. Convertir texto a vector TF-IDF
        X = vectorizer.transform([text]).toarray().astype(np.float32)
        
        # 2. Asegurar compatibilidad de features
        # El vectorizador debe tener exactamente las mismas features (palabras)
        # que el modelo fue entrenado.
        expected_features = model.net[0].in_features
        if X.shape[1] != expected_features:
            if X.shape[1] > expected_features:
                # Si el vectorizador nuevo tiene más palabras, truncar
                X = X[:, :expected_features]
            else:
                # Si tiene menos, rellenar con ceros (padding)
                X_padded = np.zeros((X.shape[0], expected_features), dtype=np.float32)
                X_padded[:, :X.shape[1]] = X
                X = X_padded

        # 3. Predecir
        with torch.no_grad():
            logits = model(torch.from_numpy(X))
            # Aplicamos Softmax para convertir logits en probabilidades (0-1)
            probs_tensor = torch.softmax(logits, dim=1)

        probs = probs_tensor.cpu().numpy().squeeze(0)
        
        # 4. Devolver diccionario (multiplicado por 100)
        return {meta["areas"][i]: float(probs[i] * 100.0) for i in range(len(meta["areas"]))}

    except Exception as e:
        st.error(f"Error durante la predicción: {e}")
        return {}


# ============================
# 7. Componente 5: Interfaz de Usuario
# ============================
def render_training_section():
    """
    Renderiza la página "Entrenar IA".
    
    Usa st.session_state para manejar la caché del modelo y evitar
    recargarlo innecesariamente.
    """
    # Título formal sin emojis
    st.subheader("Entrenamiento del Modelo Neuronal")
    
    # Manejo de caché manual (más robusto que @st.cache_resource)
    if "ml_model_cache" not in st.session_state:
        st.session_state.ml_model_cache = {
            "model": None, "vect": None, "meta": None, "loaded": False
        }

    # Intentar cargar el modelo solo si no está cargado
    if not st.session_state.ml_model_cache["loaded"]:
        if (os.path.exists(VECT_PATH) and os.path.exists(MODEL_PATH) and os.path.exists(META_PATH)):
            with st.spinner("Cargando modelo de IA..."):
                model, vect, meta = load_model_and_vectorizer()
                st.session_state.ml_model_cache["model"] = model
                st.session_state.ml_model_cache["vect"] = vect
                st.session_state.ml_model_cache["meta"] = meta
        
        st.session_state.ml_model_cache["loaded"] = True

    # Usar las variables cacheadas
    model = st.session_state.ml_model_cache.get("model")
    meta = st.session_state.ml_model_cache.get("meta")

    if model and meta:
        st.success("Modelo neuronal disponible")
        st.caption(f"Áreas activas: {', '.join(meta['areas'])}")
    else:
        st.info("No hay modelo entrenado (pulsa 'Entrenar' para crear uno).")

    # --- Hiperparámetros de Entrenamiento ---
    epochs = st.number_input("Épocas", 1, 200, 10)
    max_feat = st.number_input("TF-IDF max features", 1000, 50000, 20000, step=1000)

    # --- Botón de Entrenamiento ---
    if st.button("Entrenar IA desde feedback"):
        try:
            with st.spinner("Entrenando... esto puede tardar varios minutos."):
                # 1. Ejecutar la función de entrenamiento
                train_nn_multi_from_feedback(
                    areas=AREAS_MASTER, 
                    epochs=int(epochs), 
                    max_features=int(max_feat)
                )
            
            # 2. Limpiar la caché
            # Esto fuerza a la app a recargar el *nuevo* modelo la próxima vez
            st.session_state.ml_model_cache["loaded"] = False
            st.session_state.ml_model_cache["model"] = None
            
            st.success("¡Modelo re-entrenado con éxito!")
            # Ya no se hace st.rerun(), para que las tablas no desaparezcan
            
        except Exception as e:
            st.error(f"Error entrenando: {e}")