import streamlit as st
import pandas as pd
import joblib
import cv2
import numpy as np
import os
import re  
from PIL import Image

# CONFIGURACIÓN DE LA PÁGINA
st.set_page_config(page_title="Airbnb AI Tournament", page_icon="🏆", layout="wide")

# Archivo de base de datos de usuarios
DB_FILE = 'usuarios_grid_db.pkl'


def limpiar_texto(text_series):
    """
    Limpia el texto eliminando emojis, puntuación y convirtiendo a minúsculas.
    """
    def clean(text):
        if pd.isna(text): return ""
        text = str(text).lower()
        # Eliminar caracteres especiales y emojis
        text = re.sub(r'[^\w\s]', '', text) 
        return text

    return text_series.apply(clean)

# CARGA DE RECURSOS
@st.cache_resource
def load_resources():
   
    try:
        model = joblib.load('modelo_airbnb.pkl')     
        info = joblib.load('info_modelo.pkl')        
        df = pd.read_csv('listings.csv')
        barrios = sorted(df['neighbourhood_group'].unique())
        tipos = sorted(df['room_type'].unique())
    except FileNotFoundError:
        model, info, barrios, tipos = None, None, [], []
    except Exception as e:
        st.error(f"Error cargando el modelo: {e}")
        return None, None, [], [], None

    # Cargar Detector Facial 
    try:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    except:
        st.error("Error cargando Haar Cascade de OpenCV")
        face_cascade = None
    
    return model, info, barrios, tipos, face_cascade

# Funciones de persistencia de usuarios
def load_users_db():
    if os.path.exists(DB_FILE): return joblib.load(DB_FILE)
    return {}

def save_users_db(db):
    joblib.dump(db, DB_FILE)

# MOTOR DE VISIÓN 
def get_face_grid_embedding(face_img):
    """
    Divide la cara en 4 zonas (2x2) y extrae histogramas de cada una.
    """
    #Escala de grises 
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    
    #Normalizar tamaño
    gray = cv2.resize(gray, (100, 100))
    
    #Dividir en 4 cuadrantes
    h, w = gray.shape
    half_h, half_w = h//2, w//2
    
    quarters = [
        gray[0:half_h, 0:half_w],       
        gray[0:half_h, half_w:w],       
        gray[half_h:h, 0:half_w],      
        gray[half_h:h, half_w:w]       
    ]
    
    #Calcular histogramas
    histograms = []
    for q in quarters:
        hist = cv2.calcHist([q], [0], None, [256], [0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        histograms.append(hist)
        
    return histograms

def compare_faces_grid(hist_list1, hist_list2):
    """Compara las 4 zonas y devuelve similitud promedio."""
    if hist_list1 is None or hist_list2 is None: return 0.0
    
    scores = []
    for h1, h2 in zip(hist_list1, hist_list2):
        score = cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)
        scores.append(score)
    return np.mean(scores)

def process_camera_image(img_file, face_cascade):
    if img_file is None: return None, None, False

    file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    
    #Detección
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(img_gray, 1.1, 5, minSize=(60, 60))
    
    face_grid_data = None
    face_detected = False
    
    for (x, y, w, h) in faces:
        face_detected = True
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        #Extraer rejilla de la cara detectada
        face_crop = img[y:y+h, x:x+w]
        face_grid_data = get_face_grid_embedding(face_crop)
        break 

    img_display = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img_display, face_grid_data, face_detected

# GESTIÓN DE SESIÓN
if 'logged_in' not in st.session_state: st.session_state.logged_in = False
if 'username' not in st.session_state: st.session_state.username = ""

model, info, barrios, tipos, face_cascade = load_resources()
users_db = load_users_db()

# PANTALLA DE ACCESO (LOGIN)
if not st.session_state.logged_in:
    st.title("Acceso Biométrico")
    
    tab1, tab2 = st.tabs(["Entrar", "Registrarse"])

    with tab1:
        st.info("Mira de frente a la cámara.")
        img_login = st.camera_input("Login", key="cam_login")
        if img_login:
            if face_cascade is None:
                st.error("Error crítico: No se cargó el detector facial.")
            else:
                img_proc, current_grid, detected = process_camera_image(img_login, face_cascade)
                if detected:
                    st.image(img_proc, width=300)
                    best_match, best_score = None, 0.0
                    
                    for name, saved_grid in users_db.items():
                        score = compare_faces_grid(saved_grid, current_grid)
                        if score > best_score: best_score, best_match = score, name
                    
                    # Umbral de seguridad
                    if best_score > 0.80:
                        st.success(f"Hola {best_match} ({best_score:.2f})")
                        st.session_state.logged_in = True
                        st.session_state.username = best_match
                        st.rerun()
                    else:
                        st.error(f"No reconocido ({best_score:.2f})")
                else: st.warning("No se detectó cara.")

    with tab2:
        new_user = st.text_input("Usuario")
        img_reg = st.camera_input("Registro", key="cam_reg")
        if st.button("Registrar") and new_user and img_reg:
            if face_cascade is None:
                st.error("No se cargó el detector facial.")
            else:
                img_proc, grid_data, detected = process_camera_image(img_reg, face_cascade)
                if detected:
                    users_db[new_user] = grid_data
                    save_users_db(users_db)
                    st.success(f"Usuario {new_user} registrado.")
                else: st.error("Cara no válida.")

# APLICACIÓN PRINCIPAL
else:
    with st.sidebar:
        st.success(f"**{st.session_state.username}**")
        if st.button("Salir"):
            st.session_state.logged_in = False
            st.rerun()
        st.divider()
        st.title("Menú")
        # Navegación actualizada
        opcion = st.radio("Ir a:", ["Predicción", "Torneo de Modelos"])
        st.markdown("---")
        if info and 'ganador' in info:
            st.caption(f"Modelo Activo:\n**{info['ganador']}**")

    # --- PREDICCIÓN ---
    if opcion == "Predicción":
        st.title("Estimador de Precios")
        
        if model is None:
            st.error("Ejecuta 'entrenar_modelo.py' para generar el torneo.")
        else:
            c1, c2 = st.columns(2)
            neigh = c1.selectbox("Barrio", barrios)
            rtype = c1.selectbox("Tipo", tipos)
            min_nights = c1.number_input("Noches mínimas", 1, 365, 2)
            avail = c2.slider("Disponibilidad", 0, 365, 180)
            reviews = c2.number_input("Reseñas", 0, 1000, 25)
            
            st.subheader("Descripción (NLP)")
            desc = st.text_area("Descripción:", "Modern apartment in city center")
            
            if st.button("CALCULAR PRECIO"):
                # DataFrame con nombres de columnas exactos a los del entrenamiento
                df_in = pd.DataFrame([[neigh, rtype, min_nights, avail, reviews, desc]], 
                                     columns=['neighbourhood_group','room_type','minimum_nights',
                                              'availability_365','number_of_reviews','name'])
                
                try:
                    pred = model.predict(df_in)[0]
                    st.balloons()
                    st.success(f"Precio Estimado: **{pred:.2f} €**")
                    
                    if info and 'ganador' in info:
                        st.info(f"Cálculo realizado por el modelo ganador del torneo: **{info['ganador']}**")
                except Exception as e:
                    st.error(f"Error en la predicción: {e}")

    # DASHBOARD: TORNEO MAS LIMPIEZA 
    elif opcion == "Torneo de Modelos":
        st.title("Resultados y Análisis de Datos")
        
        if info is None or 'resultados_torneo' not in info:
            st.error("No hay datos del torneo. Ejecuta el nuevo 'entrenar_modelo.py'.")
        else:
            # Sección Ganador
            st.markdown(f"""
            ### Ganador del Torneo: **{info['ganador']}**
            """)
            
            c1, c2, c3 = st.columns(3)
            c1.metric("MAE", f"{info['mae']:.2f} €", delta="El mejor", delta_color="normal")
            c2.metric("R² Score", f"{info['r2']:.2f}")
            c3.metric("RMSE", f"{info['rmse']:.2f} €")
            
            st.divider()

            # PESTAÑAS DETALLADAS
            tab_torneo, tab_limpieza, tab_analisis = st.tabs([
                "Comparativa del Torneo", 
                "Limpieza de Datos", 
                "Detalles Ganador"
            ])
            
            # 1. Pestaña Torneo
            with tab_torneo:
                st.subheader("Clasificación de Modelos")
                res_df = info['resultados_torneo'].copy().set_index('Modelo')
                st.bar_chart(res_df['MAE'], color="#FFD700")
                st.dataframe(res_df.style.highlight_min(subset=['MAE'], color='lightgreen'))
                
                if os.path.exists('grafica_torneo.png'):
                    st.image(Image.open('grafica_torneo.png'), caption="Gráfica generada en entrenamiento")

            # 2. Pestaña Limpieza
            with tab_limpieza:
                st.header("Análisis de Calidad de Datos ")
                
                # Métricas de limpieza
                n_eliminados = info.get('registros_eliminados', 0)
                st.info(f"Se ha aplicado el **Rango Intercuartílico** para detectar precios fraudulentos o erróneos.")
                st.metric("Registros Eliminados", n_eliminados, delta="Datos depurados", delta_color="normal")
                
                st.markdown("---")
                
                # Columnas para comparar Antes vs Después
                col_antes, col_despues = st.columns(2)
                
                with col_antes:
                    st.subheader("1. Antes de Limpiar")
                    st.markdown("Se observan precios extremos.")
                    # Tabla de muestra sucia
                    st.write("**Muestra de datos originales:**")
                    st.dataframe(info.get('datos_sucios', pd.DataFrame()))
                    # Imagen generada en entrenamiento
                    if os.path.exists('distribucion_antes.png'):
                        st.image(Image.open('distribucion_antes.png'), caption="Distribución Original con Outliers", use_container_width=True)
                
                with col_despues:
                    st.subheader("2. Después de Limpiar")
                    st.markdown("Distribución normalizada y lista para entrenar.")
                    # Tabla de muestra limpia
                    st.write("**Muestra de datos procesados:**")
                    st.dataframe(info.get('datos_limpios', pd.DataFrame()))
                    # Imagen generada en entrenamiento
                    if os.path.exists('distribucion_despues.png'):
                        st.image(Image.open('distribucion_despues.png'), caption="Distribución Limpia", use_container_width=True)

            # 3. Pestaña Detalles Ganador
            with tab_analisis:
                st.subheader(f"Inteligencia del {info['ganador']}")
                
                if info['feature_importance'] is not None:
                    st.write("**Variables más influyentes:**")
                    st.bar_chart(info['feature_importance'].set_index('Variable'))
                
                st.subheader("Precisión Visual")
                st.write("Predicción (Y) vs Realidad (X)")
                if os.path.exists('grafica_prediccion.png'):
                    st.image(Image.open('grafica_prediccion.png'), caption="Dispersión del modelo ganador")