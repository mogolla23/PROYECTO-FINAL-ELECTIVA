# seed_db.py
import os
import sys
import random
from faker import Faker

# =======================================================================
# 1. ARREGLAR SYS.PATH
# =======================================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

try:
    from app.utils_db import init_db, insert_cv_record, update_cv_score
    from app.ml_model import (
        load_model_and_vectorizer,
        predict_scores_per_areas,
        AREAS_MASTER,
    )
except ImportError as e:
    print(f"Error: No se pudo importar la aplicación. Asegúrate de ejecutar esto desde la raíz del proyecto.")
    print(f"Detalle: {e}")
    sys.exit(1)

# =======================================================================
# 2. BANCO DE PALABRAS CLAVE (¡SIN SUPERPOSICIONES!)
# =======================================================================
KEYWORD_BANK = {
    "Data Science": ["Pandas", "NumPy", "Scikit-learn", "TensorFlow", "Keras", "Matplotlib", "Estadística", "Jupyter"],
    "Desarrollo Backend": ["Node.js", "Django", "Flask", "Spring Boot", "Ruby on Rails", "API REST", "Microservicios", "PostgreSQL", "MongoDB"],
    "Desarrollo Frontend": ["React", "Angular", "Vue.js", "HTML5", "CSS3", "SASS", "TypeScript", "Webpack"],
    "DevOps": ["Docker", "Kubernetes", "AWS", "Azure", "Google Cloud", "CI/CD", "Jenkins", "Terraform", "Ansible"],
    "Ciberseguridad": ["Pentesting", "Análisis de malware", "Firewalls", "ISO 27001", "OWASP", "Criptografía", "SIEM", "Metasploit"],
    "Soporte IT": ["Help Desk", "Soporte técnico", "Active Directory", "Windows Server", "Redes LAN/WAN", "Hardware", "Office 365", "Zendesk"],
    "Finanzas": ["Contabilidad", "Análisis financiero", "Excel avanzado", "SAP", "Presupuestos", "Auditoría", "Impuestos", "NIIF"],
    "Recursos Humanos": ["Reclutamiento", "Selección", "Nómina", "Gestión del talento", "Clima laboral", "Capacitación", "Leyes laborales"],
    "Marketing Digital": ["SEO", "SEM", "Google Analytics", "Google Ads", "Social Media", "Content Marketing", "Email Marketing", "HubSpot"],
    "Gestión de Proyectos": ["Metodologías ágiles", "Scrum", "Kanban", "PMI", "PMP", "Gestión de riesgos", "Diagrama de Gantt", "Jira"],
}

# =======================================================================
# 3. BANCO DE JERGA (¡NO MÁS LOREM IPSUM!)
# =======================================================================
JARGON_BANK = {
    "Data Science": [
        "Desarrollo de modelos predictivos usando regresión logística.",
        "Análisis exploratorio de datos (EDA) para identificar patrones.",
        "Implementación de pipelines de datos con Scikit-learn.",
        "Experiencia en limpieza y preprocesamiento de grandes volúmenes de datos.",
    ],
    "Desarrollo Backend": [
        "Construcción de APIs RESTful escalables con Node.js y Express.",
        "Manejo de bases de datos relacionales (PostgreSQL) y NoSQL (MongoDB).",
        "Optimización de consultas de base de datos para mejorar el rendimiento.",
        "Diseño de arquitectura de microservicios para aplicaciones complejas.",
    ],
    "Desarrollo Frontend": [
        "Creación de interfaces de usuario interactivas con React y Redux.",
        "Maquetación de diseños 'pixel-perfect' desde Figma a HTML5 y CSS3.",
        "Optimización del 'bundle size' usando Webpack y 'code splitting'.",
        "Garantizar la compatibilidad entre navegadores y el diseño 'responsive'.",
    ],
    "DevOps": [
        "Automatización de la infraestructura como código (IaC) usando Terraform.",
        "Creación y gestión de 'clusters' de Kubernetes (K8s) en AWS EKS.",
        "Definición de 'pipelines' de integración y despliegue continuo (CI/CD) en Jenkins.",
        "Monitoreo de aplicaciones con Prometheus y Grafana.",
    ],
    "Ciberseguridad": [
        "Ejecución de pruebas de penetración (pentesting) en aplicaciones web.",
        "Análisis de vulnerabilidades siguiendo el top 10 de OWASP.",
        "Respuesta a incidentes de seguridad y análisis forense digital.",
        "Configuración y gestión de herramientas SIEM como Splunk.",
    ],
    "Soporte IT": [
        "Provisión de soporte técnico Nivel 1 y Nivel 2 a usuarios finales.",
        "Administración de cuentas y permisos en Active Directory.",
        "Resolución de problemas de conectividad de red y hardware.",
        "Instalación y configuración de software y sistemas operativos.",
    ],
    "Finanzas": [
        "Elaboración de informes financieros y estados de resultados.",
        "Análisis de variaciones presupuestarias y control de gastos.",
        "Manejo de contabilidad general y conciliaciones bancarias en SAP.",
        "Cumplimiento de normativas NIIF e impuestos locales.",
    ],
    "Recursos Humanos": [
        "Ciclo completo de reclutamiento y selección (R&S) de perfiles IT.",
        "Administración de personal y procesamiento de nómina quincenal.",
        "Desarrollo de planes de capacitación y evaluación del clima laboral.",
        "Gestión de relaciones laborales y cumplimiento de la ley.",
    ],
    "Marketing Digital": [
        "Optimización de campañas de Google Ads (SEM) para mejorar el ROI.",
        "Estrategias de 'link building' y 'on-page' para posicionamiento SEO.",
        "Gestión de comunidades en redes sociales y creación de contenido.",
        "Análisis de métricas en Google Analytics para la toma de decisiones.",
    ],
    "Gestión de Proyectos": [
        "Liderazgo de equipos de desarrollo bajo el marco de trabajo Scrum.",
        "Planificación de 'sprints', 'dailies' y retrospectivas.",
        "Seguimiento de hitos y gestión de riesgos del proyecto en Jira.",
        "Comunicación efectiva con 'stakeholders' y gestión de expectativas.",
    ],
}


def generate_fake_cv(fake, true_area):
    """Genera un CV falso enfocado y con jerga específica."""
    name = fake.name()
    email = fake.email()
    phone = fake.phone_number()
    filename = f"cv_{name.lower().replace(' ', '_')}.pdf"

    # Habilidades y Texto
    keywords = KEYWORD_BANK.get(true_area, [])
    jargon = JARGON_BANK.get(true_area, [])
    random.shuffle(keywords)
    random.shuffle(jargon)
    
    num_skills = random.randint(3, 6)
    skills_list = keywords[:num_skills]
    skills_str = ", ".join(skills_list)

    # Creamos un texto largo y realista
    text = f"""
    {name} | {email} | {phone}

    PERFIL PROFESIONAL
    Profesional del área de {true_area} con {random.randint(2, 10)} años de experiencia.
    {random.choice(jargon)}

    COMPETENCIAS CLAVE
    - {skills_list[0]}
    - {skills_list[1]}
    - {skills_list[2]}
    - {random.choice(keywords)}
    - {random.choice(keywords)}

    EXPERIENCIA RECIENTE
    {true_area} Specialist | {fake.company()} | 2020 - Presente
    {random.choice(jargon)}
    {random.choice(jargon)}

    Analista de {true_area} | {fake.company()} | 2018 - 2020
    {random.choice(jargon)}
    
    FORMACIÓN ACADÉMICA
    {fake.sentence()} - {fake.city()}
    """
    return {
        "name": name,
        "email": email,
        "phone": phone,
        "filename": filename,
        "filepath": filename,
        "text": text,
        "skills": skills_str,
    }

# =======================================================================
# 4. SCRIPT PRINCIPAL
# =======================================================================
def main(num_cvs=50):
    print("--- Iniciando el script de 'seeding' (Versión Mejorada) ---")
    
    init_db()
    
    print("Cargando modelo de IA (si existe)...")
    model, vect, meta = load_model_and_vectorizer()
    if model:
        print("✅ Modelo de IA cargado. Se realizarán predicciones.")
    else:
        print("⚠️ No se encontró modelo de IA. Los CVs se insertarán sin predicción.")
        
    fake = Faker("es_ES")
    
    print(f"Insertando {num_cvs} CVs falsos en la base de datos...")

    for i in range(num_cvs):
        true_area = random.choice(AREAS_MASTER)
        data = generate_fake_cv(fake, true_area)
        
        try:
            cv_id = insert_cv_record(
                filename=data["filename"],
                filepath=data["filepath"],
                text=data["text"],
                name=data["name"],
                email=data["email"],
                phone=data["phone"],
                skills=data["skills"],
            )
        except Exception as e:
            print(f"Error insertando CV: {e}")
            continue

        if model and vect and meta:
            try:
                scores = predict_scores_per_areas(data["text"], model, vect, meta)
                if scores:
                    best_area, best_score = max(scores.items(), key=lambda kv: kv[1])
                    update_cv_score(cv_id, best_score, predicted_label=best_area)
                    
                    print(f"  [{i+1}/{num_cvs}] CV {cv_id} (Real: {true_area}) -> IA: {best_area} ({best_score:.0f}%)")
                else:
                    print(f"  [{i+1}/{num_cvs}] CV {cv_id} (Real: {true_area}) -> Error en predicción.")
            except Exception as e:
                print(f"Error prediciendo CV {cv_id}: {e}")
        else:
            print(f"  [{i+1}/{num_cvs}] CV {cv_id} (Real: {true_area}) -> Insertado (sin IA).")

    print("\n--- Proceso completado ---")
    print(f"Se han añadido {num_cvs} CVs a 'cvs.db'.")


if __name__ == "__main__":
    main(num_cvs=50) # Inicia con 50