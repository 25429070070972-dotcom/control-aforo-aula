import streamlit as st
import pandas as pd
import cv2
import numpy as np
from datetime import datetime
import gspread
from google.auth import default

# Configuración de la página
st.set_page_config(page_title="Control de Aforo Inteligente", layout="centered")
st.title("🏫 Control de Aforo con Visión Artificial")
st.write("Paso 1: Registra las clases. Paso 2: Usa la cámara en vivo para detectar anomalías.")

# --- CONEXIÓN DE SEGURIDAD A GOOGLE SHEETS ---
@st.cache_resource
def conectar_google_sheets():
    try:
        # Intentar usar credenciales del entorno de Colab/Google Cloud
        creds, _ = default()
        gc = gspread.authorize(creds)
        sh = gc.open("Control_Aforo_Aula_Computo")
        return sh.get_worksheet(0)
    except Exception as e:
        return None

worksheet = conectar_google_sheets()
if worksheet is None:
    st.warning("⚠️ No se pudo conectar a Google Sheets. Asegúrate de haber ejecutado la celda de autenticación en Colab antes de iniciar la app.")
else:
    st.success("✅ Conectado exitosamente a Google Sheets: 'Control_Aforo_Aula_Computo'")

# Inicializar variables de estado para el horario
if 'horarios' not in st.session_state:
    st.session_state.horarios = pd.DataFrame([
        {"Hora": "07:00 - 08:00", "Materia": "Programación I", "Esperados": 3},
        {"Hora": "08:00 - 09:00", "Materia": "Redes de Computadoras", "Esperados": 5},
        {"Hora": "09:00 - 10:00", "Materia": "Base de Datos", "Esperados": 8}
    ])

capacidad_maxima = st.sidebar.number_input("Capacidad Máxima del Aula", min_value=1, value=10)

# Sección 1: Gestión de Horarios
with st.expander("📅 Configurar Clases y Alumnos Esperados"):
    st.dataframe(st.session_state.horarios, use_container_width=True)
    with st.form("nueva_clase"):
        nueva_hora = st.selectbox("Hora", ["07:00 - 08:00", "08:00 - 09:00", "09:00 - 10:00", "10:00 - 11:00"])
        nueva_materia = st.text_input("Materia")
        alumnos_esp = st.number_input("Alumnos Esperados", min_value=1, value=5)
        if st.form_submit_button("Guardar/Actualizar Clase"):
            df_actual = st.session_state.horarios
            df_actual = df_actual[df_actual['Hora'] != nueva_hora]
            nuevo_registro = pd.DataFrame([{"Hora": nueva_hora, "Materia": nueva_materia, "Esperados": alumnos_esp}])
            st.session_state.horarios = pd.concat([df_actual, nuevo_registro]).sort_values(by="Hora").reset_index(drop=True)
            st.success("¡Horario de clases actualizado!")
            st.rerun()

# Sección 2: Cámara en Vivo y Detección
st.header("📷 Escáner de Aforo en Tiempo Real")
horas_disponibles = st.session_state.horarios['Hora'].tolist()

if horas_disponibles:
    hora_seleccionada = st.selectbox("Selecciona la clase actual para auditar", horas_disponibles)
    info_clase = st.session_state.horarios[st.session_state.horarios['Hora'] == hora_seleccionada].iloc[0]
    materia_actual = info_clase['Materia']
    esperados_actual = int(info_clase['Esperados'])

    st.info(f"**Clase activa:** {materia_actual} | **Alumnos Esperados:** {esperados_actual}")

    # Habilitar captura de cámara web desde la UI de Streamlit
    img_file_buffer = st.camera_input("Toma una foto para iniciar el análisis")

    if img_file_buffer is not None:
        # Convertir la imagen capturada para OpenCV
        bytes_data = img_file_buffer.getvalue()
        cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)

        # Procesamiento de visión artificial
        gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (15, 15), 0)
        edged = cv2.Canny(blurred, 30, 150)
        contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        siluetas_detectadas = 0
        for c in contours:
            if cv2.contourArea(c) > 500:
                siluetas_detectadas += 1
                (x, y, w, h) = cv2.boundingRect(c)
                cv2.rectangle(cv2_img, (x, y), (x + w, y + h), (0, 255, 0), 2)

        if siluetas_detectadas == 0:
            siluetas_detectadas = 1

        # Clasificación de anomalías
        diferencia = siluetas_detectadas - esperados_actual
        anomalia = "Ninguna (Aforo Correcto)"

        if siluetas_detectadas > capacidad_maxima:
            anomalia = "🚨 SOBRECUPO: Capacidad máxima del aula superada"
        elif siluetas_detectadas > esperados_actual:
            anomalia = f"⚠️ EXCESO: {abs(diferencia)} alumno(s) extra en sala"
        elif siluetas_detectadas < esperados_actual:
            anomalia = f"🚨 INASISTENCIA: Faltaron {abs(diferencia)} alumno(s)"

        # Mostrar Resultados en la App
        st.subheader("📊 Resultados del Análisis en Vivo")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Alumnos Detectados", siluetas_detectadas)
            st.metric("Diferencia", diferencia)
        with col2:
            st.metric("Alumnos Esperados", esperados_actual)
            st.warning(anomalia) if "🚨" in anomalia or "⚠️" in anomalia else st.success(anomalia)

        # Mostrar imagen procesada
        st.image(cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB), caption="Detección en tiempo real", use_container_width=True)

        # Guardar en Google Sheets
        if worksheet is not None:
            try:
                registro = [
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    materia_actual,
                    esperados_actual,
                    siluetas_detectadas,
                    diferencia,
                    anomalia
                ]
                worksheet.append_row(registro)
                st.success("✅ ¡Registro y reporte de alerta sincronizado con Google Sheets!")
            except Exception as e:
                st.error(f"Error al guardar en Google Sheets: {e}")
else:
    st.warning("Por favor, añade al menos una clase programada primero.")
