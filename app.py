import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import gdown

from datetime import datetime
from gradcam import generate_gradcam
from tensorflow.keras.applications.resnet50 import preprocess_input
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as PDFImage
)

from reportlab.lib.styles import getSampleStyleSheet

# =====================================
# CONFIGURACIÓN DE LA PÁGINA
# =====================================

st.set_page_config(
    page_title="Sistema Inteligente de Detección de Daños en Neumáticos",
    page_icon="🚗",
    layout="wide"
)

# =====================================
# CARGAR MODELO
# =====================================

@st.cache_resource
def cargar_modelo():

    file_id = "1NcxTUa9h2uksn1czbdlg9d1X0XJgGJfX"

    url = f"https://drive.google.com/uc?id={file_id}"

    if not os.path.exists(
        "mejor_modelo_resnet50.keras"
    ):

        st.write("Descargando modelo...")

        gdown.download(
            url,
            "mejor_modelo_resnet50.keras",
            quiet=False
        )

    st.write(
        "¿Existe el archivo?:",
        os.path.exists("mejor_modelo_resnet50.keras")
    )
    
    if os.path.exists("mejor_modelo_resnet50.keras"):

        st.write(
            "Tamaño:",
            os.path.getsize("mejor_modelo_resnet50.keras") / 1024 / 1024,
            "MB"
        )
        
    if os.path.exists("mejor_modelo_resnet50.keras"):

        st.write(
            "Primeros bytes:"
        )

        with open(
            "mejor_modelo_resnet50.keras",
            "rb"
        ) as f:

            st.write(
                f.read(20)
            )

    modelo = tf.keras.models.load_model(
        "mejor_modelo_resnet50.keras"
    )

    return modelo

model = cargar_modelo()

def generar_pdf(

    fecha,
    clase,
    confianza,
    recomendacion,

    imagen_path=None,

    gradcam_path=None
):
    
    os.makedirs(
        "reportes",
        exist_ok=True
    )

    nombre_pdf = (

        f"reportes/reporte_"

        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    )

    doc = SimpleDocTemplate(
        nombre_pdf
    )

    styles = getSampleStyleSheet()

    contenido = []

    contenido.append(

        Paragraph(
            "REPORTE DE INSPECCIÓN",
            styles["Title"]
        )
    )

    contenido.append(
        Spacer(1, 12)
    )

    contenido.append(

        Paragraph(
            f"Fecha: {fecha}",
            styles["Normal"]
        )
    )

    contenido.append(
        Spacer(1, 12)
    )

    contenido.append(

        Paragraph(
            f"Resultado: {clase.upper()}",
            styles["Heading2"]
        )
    )

    contenido.append(

        Paragraph(
            f"Confianza: {confianza:.2f}%",
            styles["Normal"]
        )
    )

    contenido.append(
        Spacer(1, 12)
    )

    if imagen_path and os.path.exists(imagen_path):

        contenido.append(

            Paragraph(
                "Imagen Analizada",
                styles["Heading3"]
            )
        )

        contenido.append(
            PDFImage(
                imagen_path,
                width=250,
                height=180
            )
        )

        contenido.append(
            Spacer(1, 12)
        )

    if gradcam_path and os.path.exists(gradcam_path):

        contenido.append(

            Paragraph(
                "Grad-CAM",
                styles["Heading3"]
            )
        )

        contenido.append(
            PDFImage(
                gradcam_path,
                width=250,
                height=180
            )
        )

        contenido.append(
            Spacer(1, 12)
        )

    contenido.append(

        Paragraph(
            "Recomendación",
            styles["Heading2"]
        )
    )

    contenido.append(

        Paragraph(
            recomendacion,
            styles["Normal"]
        )
    )

    doc.build(
        contenido
    )

    return nombre_pdf

# =====================================
# HISTORIAL CSV
# =====================================

os.makedirs(
    "historial",
    exist_ok=True
)

HISTORIAL_CSV = (
    "historial/historial.csv"
)

# =====================================
# CARPETA REPORTES
# =====================================

os.makedirs(
    "reportes",
    exist_ok=True
)

if not os.path.exists(
    HISTORIAL_CSV
):

    pd.DataFrame(

        columns=[
            "Fecha",
            "Clase",
            "Confianza"
        ]

    ).to_csv(

        HISTORIAL_CSV,

        index=False
    )

# =====================================
# CLASES
# =====================================

class_names = [
    "bulge",
    "crack",
    "good",
    "wear"
]

labels = {

    "good":
    "✅ Neumático en buen estado",

    "bulge":
    "⚠️ Neumático con abultamiento",

    "crack":
    "⚠️ Neumático con grietas",

    "wear":
    "⚠️ Neumático con desgaste"
}

# =====================================
# CSS PERSONALIZADO
# =====================================

st.markdown("""
<style>

/* =====================================
   FONDO GENERAL
===================================== */

.stApp{
    background-color:#F4F6F7;
}

/* =====================================
   SIDEBAR
===================================== */

section[data-testid="stSidebar"]{
    background-color:#0A3D62;
}

section[data-testid="stSidebar"] *{
    color:white !important;
}

/* =====================================
   TITULO PRINCIPAL
===================================== */

.titulo{

    text-align:center;

    color:#0A3D62 !important;

    font-size:38px !important;

    font-weight:900 !important;

    margin-bottom:15px;

    text-shadow:2px 2px 6px rgba(0,0,0,0.10);
}

/* =====================================
   SUBTITULO
===================================== */

.subtitulo{

    text-align:center;

    color:#1B4F72 !important;

    font-size:28px !important;

    font-weight:700 !important;

    margin-bottom:25px;
}

/* =====================================
   TEXTO GENERAL
===================================== */

p{
    color:#212121;
}

/* =====================================
   TARJETAS GENERALES
===================================== */

.bloque{

    background:white;

    padding:20px;

    border-radius:15px;

    box-shadow:0px 3px 10px rgba(0,0,0,0.10);

    margin-bottom:15px;
}

/* =====================================
   TARJETAS DE CARACTERISTICAS
===================================== */

.feature-card{

    background:#0A3D62;

    color:white !important;

    padding:18px;

    border-radius:12px;

    margin-bottom:15px;

    font-size:18px;

    font-weight:600;

    border-left:5px solid #F39C12;

    box-shadow:0px 3px 10px rgba(0,0,0,0.15);

    transition:0.3s;
}

.feature-card:hover{

    transform:translateY(-3px);

    box-shadow:0px 6px 15px rgba(0,0,0,0.20);
}

/* =====================================
   ALERTAS SUCCESS
===================================== */

[data-testid="stSuccess"]{

    background:#EAF4FF !important;

    border-left:5px solid #0A3D62 !important;

    color:#0A3D62 !important;

    border-radius:12px;
}

/* =====================================
   METRICAS
===================================== */

[data-testid="stMetric"]{

    background:white;

    border-radius:15px;

    padding:15px;

    box-shadow:0px 3px 10px rgba(0,0,0,0.10);

    border-top:4px solid #F39C12;
}

/* =====================================
   DATAFRAME
===================================== */

[data-testid="stDataFrame"]{

    background:white;

    border-radius:15px;

    overflow:hidden;
}

/* =====================================
   FILE UPLOADER
===================================== */

[data-testid="stFileUploader"]{

    background:white;

    border-radius:15px;

    padding:15px;

    box-shadow:0px 3px 10px rgba(0,0,0,0.10);
}

/* =====================================
   CAMERA INPUT
===================================== */

[data-testid="stCameraInput"]{

    background:white;

    border-radius:15px;

    padding:15px;

    box-shadow:0px 3px 10px rgba(0,0,0,0.10);
}

/* =====================================
   BOTONES
===================================== */

.stButton > button{

    background:#0A3D62 !important;

    color:white !important;

    font-size:18px !important;

    font-weight:700 !important;

    border:none !important;

    border-radius:12px !important;

    height:55px !important;

    transition:all 0.3s ease !important;
}

/* Hover */

.stButton > button:hover{

    background:#F39C12 !important;

    color:white !important;
}

/* Click */

.stButton > button:active{

    background:#F39C12 !important;

    color:white !important;
}

/* Focus */

.stButton > button:focus{

    background:#F39C12 !important;

    color:white !important;

    box-shadow:0 0 0 3px rgba(243,156,18,0.30) !important;
}

/* Texto interno del botón */

.stButton > button span{

    color:white !important;

    font-weight:700 !important;
}

/* =====================================
   BOTONES DESCARGA
===================================== */

[data-testid="stDownloadButton"] button{

    background:#0A3D62 !important;

    color:white !important;

    font-weight:700 !important;

    border-radius:12px !important;
}

[data-testid="stDownloadButton"] button:hover{

    background:#F39C12 !important;

    color:white !important;
}

/* =====================================
   IMAGENES
===================================== */

img{
    border-radius:12px;
}

/* =====================================
   ENCABEZADOS STREAMLIT
===================================== */

h1,h2,h3,h4,h5,h6{

    color:#0A3D62 !important;

    opacity:1 !important;
}

/* =====================================
   NOMBRE DE CLASES
===================================== */

.nombre-clase{

    text-align:center;

    color:#0A3D62 !important;

    font-size:22px;

    font-weight:800;

    margin-top:10px;

    margin-bottom:15px;
}

/* =====================================
   ALERTAS
===================================== */

.stAlert{

    border-radius:12px;
}

/* =====================================
   SEPARADORES
===================================== */

hr{

    border:1px solid #D6DBDF;
}

/* =====================================
   FOOTER
===================================== */

.footer{

    text-align:center;

    color:#5D6D7E !important;

    font-size:14px;

    margin-top:20px;
}

/* =====================================
   RESPONSIVE
===================================== */

@media (max-width:768px){

    .titulo{

        font-size:36px !important;
    }

    .subtitulo{

        font-size:22px !important;
    }

    .stButton > button{

        width:100%;
    }
}

/* =====================================
   FORZAR TEXTO BLANCO EN TODOS LOS BOTONES
===================================== */

button,
button p,
button span,
button div {

    color: white !important;
    fill: white !important;
    opacity: 1 !important;
}

/* Botones de Streamlit */

[data-testid="stButton"] button {

    background-color:#0A3D62 !important;

    color:white !important;

    border:none !important;
}

/* Texto interno */

[data-testid="stButton"] button * {

    color:white !important;
}

/* Hover */

[data-testid="stButton"] button:hover {

    background-color:#F39C12 !important;
}

[data-testid="stButton"] button:hover * {

    color:white !important;
}

</style>
""", unsafe_allow_html=True)

# =====================================
# FUNCIÓN PRINCIPAL DE ANÁLISIS
# =====================================

def analizar_imagen(image):

    image = image.convert("RGB")

    st.subheader(
        "Vista previa"
    )

    col1, col2, col3 = st.columns([1,2,1])

    with col2:
        st.image(
            image,
            caption="Imagen analizada",
            width=450
        )

    # =====================================
    # PREPROCESAMIENTO
    # =====================================

    img = image.resize(
        (224,224)
    )

    img_array = np.array(img)

    # Copia para Grad-CAM
    img_array_gradcam = np.expand_dims(
        img_array.copy(),
        axis=0
    )

    # Copia para ResNet50
    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    img_array = preprocess_input(
        img_array
    )
    # =====================================
    # PREDICCIÓN
    # =====================================

    prediction = model.predict(
        img_array,
        verbose=0
    )

    predicted_index = np.argmax(
        prediction
    )

    predicted_class = class_names[
        predicted_index
    ]

    confidence = np.max(
        prediction
    ) * 100
    
    if st.session_state.get("guardar_historial", False):

        nuevo_registro = pd.DataFrame([{

            "Fecha":
            datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

            "Clase":
            predicted_class,

            "Confianza":
            round(
                confidence,
                2
            )

        }])

        nuevo_registro.to_csv(

            HISTORIAL_CSV,

            mode="a",

            header=False,

            index=False
        )

        st.session_state["guardar_historial"] = False

    if predicted_class == "good":

        recomendacion = (
            "No se detectan daños visibles."
        )

    elif predicted_class == "bulge":

        recomendacion = (
            "Se detecta un abultamiento. "
            "Se recomienda inspección inmediata."
        )

    elif predicted_class == "crack":

        recomendacion = (
            "Se observan grietas. "
            "Existe riesgo de falla estructural."
        )

    elif predicted_class == "wear":

        recomendacion = (
            "Se observa desgaste avanzado. "
            "Se recomienda inspección técnica."
        )

    
    # =====================================
    # RESULTADO
    # =====================================

    st.subheader(
        "Resultado de clasificación"
    )

    if confidence / 100 >= threshold:

        if predicted_class == "good":

            st.success(
                "✅ Neumático en buen estado"
            )

        elif predicted_class == "bulge":

            st.warning(
                "⚠️ Neumático con abultamiento"
            )

        elif predicted_class == "crack":

            st.error(
                "⚠️ Neumático con grietas"
            )

        elif predicted_class == "wear":

            st.warning(
                "⚠️ Neumático con desgaste"
            )

    else:

        st.warning(
            "⚠️ Diagnóstico no concluyente."
        )

        st.info(
            "Se recomienda capturar una nueva imagen con mejor iluminación y enfoque."
        )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Confianza",
            f"{confidence:.2f}%"
        )

    with col2:

        st.metric(
            "Umbral",
            f"{threshold*100:.0f}%"
        )

    if confidence / 100 < threshold:

        st.error(
            """
            El sistema no alcanza el nivel mínimo de confianza
            configurado para emitir un diagnóstico seguro.
            """
        )
        
    # =====================================
    # INTERPRETACIÓN AUTOMÁTICA
    # =====================================

    st.subheader(
        "Interpretación automática"
    )

    if confidence / 100 >= threshold:

        recomendaciones = {

            "good":
            """
            ✅ Estado general: BUENO

            • No se detectan daños visibles.

            • El neumático aparenta encontrarse en condiciones adecuadas.

            • Se recomienda continuar con las inspecciones periódicas.
            """,

            "bulge":
            """
            ⚠️ Estado general: ABULTAMIENTO

            • Se detecta una deformación lateral.

            • Existe riesgo de reventón.

            • Se recomienda inspección inmediata por un especialista.
            """,

            "crack":
            """
            ⚠️ Estado general: GRIETAS

            • Se observan fisuras en la superficie.

            • Existe riesgo de falla estructural.

            • Se recomienda reemplazo o evaluación profesional.
            """,

            "wear":
            """
            ⚠️ Estado general: DESGASTE

            • Se observa desgaste en la banda de rodadura.

            • Puede reducir la adherencia y seguridad.

            • Se recomienda medir la profundidad del dibujo.
            """
        }

        st.info(
            recomendaciones[predicted_class]
        )

    else:

        st.warning(
            """
            Diagnóstico no concluyente.

            La confianza del modelo es inferior al umbral establecido.

            Se recomienda realizar una nueva captura con mejor iluminación y enfoque.
            """
        )
    
    # =====================================
    # PROBABILIDADES
    # =====================================

    st.subheader(
        "Probabilidades por clase"
    )

    df_probs = pd.DataFrame({

        "Clase": class_names,

        "Probabilidad (%)":

        np.round(
            prediction[0] * 100,
            2
        )

    })

    # Tabla

    st.dataframe(
        df_probs,
        use_container_width=True
    )

    # Gráfica

    st.markdown(
        "### Distribución de confianza"
    )

    st.bar_chart(
        data=df_probs,
        x="Clase",
        y="Probabilidad (%)"
    )

    # Mostrar porcentajes detallados

    st.markdown(
        "### Detalle de probabilidades"
    )

    for i, clase in enumerate(class_names):

        prob = prediction[0][i] * 100

        st.write(
            f"**{clase.upper()}** : {prob:.2f}%"
        )

    # =====================================
    # INTERPRETACIÓN
    # =====================================

    st.subheader(
        "Interpretación"
    )

    if predicted_class == "good":

        st.success(
            "No se detectan daños visibles en el neumático."
        )

    elif predicted_class == "bulge":

        st.warning(
            "Se detecta un posible abultamiento. Se recomienda inspección inmediata."
        )

    elif predicted_class == "crack":

        st.error(
            "Se detectan grietas que podrían comprometer la seguridad."
        )

    elif predicted_class == "wear":

        st.warning(
            "Se observa desgaste en la banda de rodadura."
        )
    
    os.makedirs(
        "imagenes",
        exist_ok=True
    )
    
    # =====================================
    # GRAD-CAM
    # =====================================

    st.subheader(
        "Visualización Grad-CAM"
    )

    original_image = np.array(
        image
    )

    imagen_path = (
        "imagenes/ultima_imagen.jpg"
    )

    image.save(
        imagen_path
    )

    heatmap, gradcam_image = generate_gradcam(

        model,

        original_image,

        img_array_gradcam
    )

    
    # =====================================
    # GUARDAR RESULTADOS EN SESSION STATE
    # =====================================

    gradcam_path = "imagenes/ultimo_gradcam.jpg"

    if heatmap is not None and gradcam_image is not None:

        Image.fromarray(
            gradcam_image
        ).save(
            gradcam_path
        )

    st.session_state["resultado_prediccion"] = {

        "clase": predicted_class,

        "confianza": confidence,

        "recomendacion": recomendacion,

        "imagen_path": imagen_path,

        "gradcam_path": gradcam_path
    }

    # -------------------------------
    # Convertir heatmap a imagen
    # -------------------------------

    if heatmap is not None and gradcam_image is not None:

        import cv2

        heatmap_img = np.uint8(255 * heatmap)

        heatmap_img = cv2.resize(
            heatmap_img,
            (
                original_image.shape[1],
                original_image.shape[0]
            )
        )

        heatmap_img = cv2.applyColorMap(

            heatmap_img,

            cv2.COLORMAP_JET
        )

        heatmap_img = cv2.cvtColor(

            heatmap_img,

            cv2.COLOR_BGR2RGB
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.image(

                original_image,

                caption="Imagen Original",

                use_container_width=True
            )

        with col2:

            st.image(

                heatmap_img,

                caption="Mapa Grad-CAM",

                use_container_width=True
            )

        with col3:

            st.image(

                gradcam_image,

                caption="Superposición",

                use_container_width=True
            )

    else:

        st.warning(
            "No fue posible generar Grad-CAM."
        )

 
    # =====================================
    # NUEVO ANÁLISIS
    # =====================================

    st.write("")

    if st.session_state.get("origen") == "camara":

        if st.button(
            "📷 Nuevo análisis",
            use_container_width=True
        ):

            st.session_state.pop(
                "ultima_imagen",
                None
            )

            st.session_state.pop(
                "analisis_realizado",
                None
            )

            st.session_state.pop(
                "resultado_mostrado",
                None
            )

            st.session_state.pop(
                "resultado_prediccion",
                None
            )

            st.session_state.pop(
                "pdf_generado",
                None
            )

            st.rerun()
# =====================================
# SIDEBAR
# =====================================

if os.path.exists("assets/logo.png"):

    st.sidebar.image(
        "assets/logo.png",
        width=180
    )

else:

    st.sidebar.warning(
        "⚠️ Logo no encontrado"
    )

st.sidebar.title(
    "Sistema Inteligente"
)

# =====================================
# UMBRAL DE CONFIANZA
# =====================================

st.sidebar.subheader(
    "Configuración"
)

threshold = st.sidebar.slider(

    "Umbral de confianza",

    min_value=0.0,
    max_value=1.0,

    value=0.70,

    step=0.01
)

opciones_menu = [
    "🏠 Inicio",
    "📷 Escanear neumático",
    "🖼️ Cargar imagen",
    "📊 Historial",
    "📄 Reportes",
    "ℹ️ Acerca del sistema"
]

if "menu" not in st.session_state:
    st.session_state.menu = "🏠 Inicio"

menu = st.sidebar.radio(
    "Menú",
    opciones_menu,
    index=opciones_menu.index(
        st.session_state.menu
    )
)

st.session_state.menu = menu

# =====================================
# PÁGINA INICIO
# =====================================

if menu == "🏠 Inicio":

    st.markdown(
        """
        <p class='titulo'>
        Sistema Inteligente de Detección
        de Daños en Neumáticos
        </p>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <p class='subtitulo'>
        Basado en Deep Learning (ResNet50)
        </p>
        """,
        unsafe_allow_html=True
    )

    # Banner principal

    if os.path.exists("assets/banner.png"):

        st.image(
            "assets/banner.png",
            use_container_width=True
        )

    else:

        st.warning(
            "⚠️ Banner no encontrado"
        )

    st.write("")

    # Características

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="feature-card">
        ✓ Detección automática
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="feature-card">
        ✓ Grad-CAM
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="feature-card">
        ✓ Reportes PDF
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="feature-card">
        ✓ Compatible con móviles
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.write("")

    st.subheader(
        "Tipos de daños detectados"
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        try:

            st.image(
                "assets/good.png",
                use_container_width=True
            )

        except:

            st.warning(
                "GOOD no encontrado"
            )

        st.markdown("""
        <p class="nombre-clase">
        GOOD
        </p>
        """, unsafe_allow_html=True)

    with c2:

        try:

            st.image(
                "assets/bulge.png",
                use_container_width=True
            )

        except:

            st.warning(
                "BULGE no encontrado"
            )

        st.markdown("""
        <p class="nombre-clase">
        BULGE
        </p>
        """, unsafe_allow_html=True)

    with c3:

        try:

            st.image(
                "assets/crack.png",
                use_container_width=True
            )

        except:

            st.warning(
                "CRACK no encontrado"
            )

        st.markdown("""
        <p class="nombre-clase">
        CRACK
        </p>
        """, unsafe_allow_html=True)

    with c4:

        try:

            st.image(
                "assets/wear.png",
                use_container_width=True
            )

        except:

            st.warning(
                "WEAR no encontrado"
            )

        st.markdown("""
        <p class="nombre-clase">
        WEAR
        </p>
        """, unsafe_allow_html=True)

    st.write("")
    st.write("")

    st.info(
        """
        Este sistema utiliza técnicas de Visión Artificial
        y Deep Learning mediante una red neuronal ResNet50
        para detectar automáticamente daños en neumáticos.

        El sistema puede identificar:

        • Neumáticos en buen estado (GOOD)

        • Abultamientos (BULGE)

        • Grietas (CRACK)

        • Desgaste (WEAR)

        Además incorpora explicabilidad mediante Grad-CAM
        para mostrar las regiones utilizadas por la IA.
        """
    )

    # =====================================
    # ESTADÍSTICAS DEL SISTEMA
    # =====================================

    st.write("")
    st.subheader("📊 Estadísticas del Sistema")

    try:

        history_df = pd.read_csv(
            HISTORIAL_CSV
        )

    except pd.errors.EmptyDataError:

        history_df = pd.DataFrame()

    except Exception as e:

        st.error(
            f"Error al leer historial: {e}"
        )

        history_df = pd.DataFrame()


    if not history_df.empty:

        total_analisis = len(history_df)

        good_count = len(
            history_df[
                history_df["Clase"] == "good"
            ]
        )

        wear_count = len(
            history_df[
                history_df["Clase"] == "wear"
            ]
        )

        crack_count = len(
            history_df[
                history_df["Clase"] == "crack"
            ]
        )

        bulge_count = len(
            history_df[
                history_df["Clase"] == "bulge"
            ]
        )

        # Porcentajes

        porcentaje_buenos = (
            good_count / total_analisis
        ) * 100

        porcentaje_danados = (
            (wear_count + crack_count + bulge_count)
            / total_analisis
        ) * 100

        # Métricas

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Total de análisis",
                total_analisis
            )

        with col2:

            st.metric(
                "Neumáticos Aptos",
                f"{porcentaje_buenos:.1f}%"
            )

        with col3:

            st.metric(
                "Neumáticos con Daños",
                f"{porcentaje_danados:.1f}%"
            )

        st.write("")

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "GOOD",
                good_count
            )

        with col2:

            st.metric(
                "WEAR",
                wear_count
            )

        with col3:

            st.metric(
                "CRACK",
                crack_count
            )

        with col4:

            st.metric(
                "BULGE",
                bulge_count
            )

    else:

        st.info(
            "Aún no existen análisis registrados."
        )

    st.write("")
    st.write("")

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "📷 Escanear neumático",
            use_container_width=True
        ):
            st.session_state.menu = "📷 Escanear neumático"
            st.rerun()

    with col2:

        if st.button(
            "🖼️ Cargar imagen",
            use_container_width=True
        ):
            st.session_state.menu = "🖼️ Cargar imagen"
            st.rerun()

# =====================================
# PÁGINA ESCANEAR NEUMÁTICO
# =====================================

elif menu == "📷 Escanear neumático":

    from PIL import ImageEnhance

    st.markdown("""
    <div style="
    background:white;
    padding:18px;
    border-radius:12px;
    border-left:5px solid #0A3D62;
    box-shadow:0px 2px 8px rgba(0,0,0,0.08);
    margin-bottom:15px;
    ">

    <h4 style="color:#0A3D62;margin:0;">
    📷 Captura del neumático
    </h4>

    <p style="margin-top:10px;color:#212121;">
    Capture una fotografía del neumático con buena iluminación y enfoque.
    Si utiliza un celular puede activar el flash y zoom desde la cámara del dispositivo.
    </p>

    </div>
    """, unsafe_allow_html=True)

    imagen_camara = st.camera_input(
        "",
        label_visibility="collapsed"
    )

    if imagen_camara is not None:
        
        if (
            "ultima_captura" not in st.session_state
            or
            st.session_state["ultima_captura"] != imagen_camara.name
        ):

            st.session_state["ultima_captura"] = imagen_camara.name

            st.session_state["imagen_original"] = Image.open(
                imagen_camara
            )

        if "imagen_original" not in st.session_state:
            st.stop()

        if "imagen_original" not in st.session_state:

            st.warning(
                "Capture una nueva fotografía."
            )

            st.stop()

        image = st.session_state["imagen_original"].copy()

        st.subheader("⚙ Ajustes de imagen")

        col1, col2 = st.columns(2)

        with col1:

            angulo = st.selectbox(
                "Rotar imagen",
                [0, 90, 180, 270]
            )

        with col2:

            zoom = st.slider(
                "Zoom",
                min_value=1,
                max_value=4,
                value=1
            )

        brillo = st.slider(
            "Brillo",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.1
        )

        contraste = st.slider(
            "Contraste",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.1
        )

        # ==========================
        # ROTACIÓN
        # ==========================

        image = image.rotate(
            -angulo,
            expand=True
        )

        # ==========================
        # ZOOM DIGITAL
        # ==========================

        if zoom > 1:

            w, h = image.size

            nw = w // zoom
            nh = h // zoom

            left = (w - nw) // 2
            top = (h - nh) // 2

            image = image.crop(
                (
                    left,
                    top,
                    left + nw,
                    top + nh
                )
            )

            image = image.resize(
                (w, h)
            )

        # ==========================
        # BRILLO
        # ==========================

        enhancer = ImageEnhance.Brightness(
            image
        )

        image = enhancer.enhance(
            brillo
        )

        # ==========================
        # CONTRASTE
        # ==========================

        enhancer = ImageEnhance.Contrast(
            image
        )

        image = enhancer.enhance(
            contraste
        )

        st.subheader("Vista previa ajustada")

        st.image(
            image,
            width=500
        )

        if st.button(
            "🔍 Analizar imagen",
            use_container_width=True
        ):

            st.session_state["ultima_imagen"] = image
            st.session_state["analisis_realizado"] = True
            st.session_state["origen"] = "camara"

            st.session_state["guardar_historial"] = True
            st.session_state["analisis_realizado"] = True

        if (
            st.session_state.get("analisis_realizado", False)
            and
            "ultima_imagen" in st.session_state
        ):

            if "resultado_mostrado" not in st.session_state:

                analizar_imagen(
                    st.session_state["ultima_imagen"]
                )
        
        if "resultado_prediccion" in st.session_state:

            st.subheader("Reporte PDF")

            if st.button(
                "📄 Generar PDF",
                key="pdf_camara"
            ):

                datos = st.session_state[
                    "resultado_prediccion"
                ]

                pdf_path = generar_pdf(

                    fecha=datetime.now().strftime(
                        "%d/%m/%Y %H:%M:%S"
                    ),

                    clase=datos["clase"],

                    confianza=datos["confianza"],

                    recomendacion=datos["recomendacion"],

                    imagen_path=datos["imagen_path"],

                    gradcam_path=datos["gradcam_path"]
                )

                st.session_state[
                    "pdf_generado"
                ] = pdf_path
                
        if "pdf_generado" in st.session_state:

            with open(
                st.session_state["pdf_generado"],
                "rb"
            ) as file:

                st.download_button(
                    "⬇ Descargar PDF",
                    data=file,
                    file_name=os.path.basename(
                        st.session_state["pdf_generado"]
                    ),
                    mime="application/pdf"
                )

# =====================================
# PÁGINA CARGAR IMAGEN
# =====================================

elif menu == "🖼️ Cargar imagen":

    st.header(
        "🖼️ Cargar imagen"
    )

    uploaded_file = st.file_uploader(

        "Seleccione una imagen",

        type=[
            "jpg",
            "jpeg",
            "png",
            "bmp",
            "webp",
            "tiff",
            "tif"
        ]
    )
    
    if uploaded_file is None:

        st.session_state.pop(
            "resultado_prediccion",
            None
        )

        st.session_state.pop(
            "pdf_generado",
            None
        )

        st.session_state.pop(
            "analisis_realizado",
            None
        )

        st.session_state.pop(
            "resultado_mostrado",
            None
        )

        st.session_state.pop(
            "ultima_imagen",
            None
        )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("RGB")
        except:
            st.error("Imagen no válida")

        st.image(
            image,
            caption="Vista previa",
            width=450
        )

        if st.button(
            "🔍 Analizar imagen",
            use_container_width=True
        ):
            
            st.session_state["ultima_imagen"] = image
            st.session_state["analisis_realizado"] = True
            st.session_state["guardar_historial"] = True
            st.session_state["ultima_prediccion_guardada"] = False
            st.session_state["analisis_realizado"] = True
            
            st.session_state.pop(
                "pdf_generado",
                None
            )
            st.session_state["origen"] = "archivo"

        if (
            st.session_state.get("analisis_realizado", False)
            and
            "ultima_imagen" in st.session_state
        ):

            analizar_imagen(
                st.session_state["ultima_imagen"]
            )
                
    if (
        uploaded_file is not None
        and
        "resultado_prediccion" in st.session_state
    ):

        st.subheader("Reporte PDF")

        if st.button("📄 Generar PDF"):

            datos = st.session_state["resultado_prediccion"]

            try:

                pdf_path = generar_pdf(
                    fecha=datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
                    clase=datos["clase"],
                    confianza=datos["confianza"],
                    recomendacion=datos["recomendacion"],
                    imagen_path=datos["imagen_path"],
                    gradcam_path=datos["gradcam_path"]
                )

                st.session_state["pdf_generado"] = pdf_path

                st.success("PDF generado correctamente")

            except Exception as e:

                st.error(f"Error generando PDF: {e}")
            
    if "pdf_generado" in st.session_state:

        with open(
            st.session_state["pdf_generado"],
            "rb"
        ) as file:

            st.download_button(
                "⬇ Descargar PDF",
                data=file,
                file_name=os.path.basename(
                    st.session_state["pdf_generado"]
                ),
                mime="application/pdf"
            )
                        
# =====================================
# HISTORIAL
# =====================================

elif menu == "📊 Historial":

    st.header(
        "📊 Historial de Predicciones"
    )

    try:

        historial_df = pd.read_csv(
            HISTORIAL_CSV
        )

    except pd.errors.EmptyDataError:

        historial_df = pd.DataFrame()

    except Exception as e:

        st.error(
            f"Error al leer historial: {e}"
        )

        historial_df = pd.DataFrame()
        

    if historial_df.empty:

        st.warning(
            "No existen registros."
        )

    else:

        # =====================
        # BUSCAR POR FECHA
        # =====================

        st.subheader(
            "🔍 Buscar por fecha"
        )

        fecha_busqueda = st.text_input(

            "Ingrese fecha (YYYY-MM-DD)"
        )

        df_filtrado = historial_df.copy()

        if fecha_busqueda:

            df_filtrado = historial_df[

                historial_df[
                    "Fecha"
                ].astype(str).str.contains(
                    fecha_busqueda
                )
            ]

        st.dataframe(

            df_filtrado,

            use_container_width=True
        )

        # =====================
        # DESCARGAR CSV
        # =====================

        csv = df_filtrado.to_csv(

            index=False

        ).encode(
            "utf-8"
        )

        st.download_button(

            label=
            "📥 Descargar CSV",

            data=csv,

            file_name=
            "historial.csv",

            mime=
            "text/csv"
        )

        # =====================
        # LIMPIAR HISTORIAL
        # =====================

        if st.button(
            "🗑 Limpiar historial"
        ):

            pd.DataFrame(

                columns=[
                    "Fecha",
                    "Clase",
                    "Confianza"
                ]

            ).to_csv(

                HISTORIAL_CSV,

                index=False
            )

            st.success(
                "Historial eliminado."
            )

            st.rerun()

# =====================================
# REPORTES
# =====================================

elif menu == "📄 Reportes":

    st.header(
        "📄 Reportes"
    )

    st.info(
        "Aquí se mostrarán todos los reportes PDF generados."
    )

    import os

    carpeta_reportes = "reportes"

    if not os.path.exists(
        carpeta_reportes
    ):

        st.warning(
            "La carpeta reportes no existe."
        )

    else:

        archivos_pdf = [

            archivo

            for archivo in os.listdir(
                carpeta_reportes
            )

            if archivo.endswith(
                ".pdf"
            )
        ]

        if len(
            archivos_pdf
        ) == 0:

            st.warning(
                "No existen reportes generados."
            )

        else:

            st.success(
                f"Se encontraron {len(archivos_pdf)} reportes."
            )

            for archivo in archivos_pdf:

                ruta_pdf = os.path.join(
                    carpeta_reportes,
                    archivo
                )

                with open(
                    ruta_pdf,
                    "rb"
                ) as pdf:

                    st.download_button(

                        label=
                        f"📥 {archivo}",

                        data=pdf,

                        file_name=
                        archivo,

                        mime=
                        "application/pdf"
                    )

# =====================================
# ACERCA DEL SISTEMA
# =====================================

elif menu == "ℹ️ Acerca del sistema":

    st.header(
        "ℹ️ Acerca del sistema"
    )

    st.markdown(
        """
        ### Proyecto de Tesis

        Desarrollo de un Sistema de Visión Artificial
        basado en Deep Learning para la Detección
        de Daños en Neumáticos.
        
        ### Descripción
        
        Sistema desarrollado como proyecto de tesis para
        la detección automática de daños en neumáticos 
        utilizando técnicas deVisión Artificial y Deep Learning.

        El sistema emplea una red neuronal convolucional ResNet50 
        entrenada para identificar los siguientes estados:

        ✔ GOOD (Neumático en buen estado)<br>
        ✔ BULGE (Abultamiento)<br>
        ✔ CRACK (Grietas)<br>
        ✔ WEAR (Desgaste)<br>

        Además, incorpora técnicas de explicabilidad mediante Grad-CAM 
        para visualizar las regiones utilizadas por la inteligencia artificial 
        durante la clasificación.
        
        ### Características

        ✔ Detección automática de daños en neumáticos.<br>
        ✔ Captura de imágenes mediante cámara.<br>
        ✔ Carga de imágenes desde archivos.<br>
        ✔ Visualización Grad-CAM.<br>
        ✔ Generación de reportes PDF.<br>
        ✔ Historial de análisis.<br>
        ✔ Interfaz web desarrollada con Streamlit.<br>
        ✔ Compatible con dispositivos móviles.<br>
        
        ### Estructura del Proyecto

        Proyecto_Tesis/

        ├── app.py

        ├── gradcam.py

        ├── requirements.txt

        ├── README.md

        ├── assets/

        │   ├── logo.png

        │   ├── banner.png

        │   ├── good.png

        │   ├── bulge.png

        │   ├── crack.png

        │   └── wear.png

        │── mejor_modelo_resnet50.keras

        ├── historial/

        │   └── historial.csv

        ├── imagenes/

        ├── reportes/
      
        
        ### Instalación

        ### 1. Clonar el proyecto

        git clone URL_DEL_PROYECTO

        ### 2. Ingresar al directorio

        cd Proyecto_Tesis

        ### 3. Instalar dependencias

        pip install -r requirements.txt
        

        ### Ejecución

        Ejecutar el sistema mediante:

        streamlit run app.py

        Posteriormente abrir en el navegador:

        http://localhost:8501

        ### Funcionamiento

        ✔ Seleccionar una imagen o capturar una fotografía.<br>
        ✔ El sistema procesa la imagen.<br>
        ✔ Se ejecuta la clasificación mediante ResNet50.<br>
        ✔ Se muestra la predicción y nivel de confianza.<br>
        ✔ Se genera la visualización Grad-CAM.<br>
        ✔ El usuario puede generar un reporte PDF.<br>
        
        ### Dataset

        El modelo fue entrenado utilizando una dataset de 1840 
        imágenes de neumáticos clasificadas en cuatro categorías:

        ✔ GOOD<br>
        ✔ BULGE<br>
        ✔ CRACK<br>
        ✔ WEAR<br>


        ### Tecnologías

        <div style="
        color:#212121;
        font-size:18px;
        font-weight:600;
        ">

        ✔ Python<br>
        ✔ TensorFlow<br>
        ✔ ResNet50<br>
        ✔ Streamlit<br>
        ✔ NumPy<br>
        ✔ Pandas<br>
        ✔ OpenCV<br>
        ✔ Matplotlib<br>
        ✔ ReportLab<br>
        ✔ Grad-CAM<br>

        </div>

        ### Autores

        CONTRERAS REYES EDLI VICTORIA \n
        ROMERO ORELLANA CRISTHIAN JACINTO
        
        Ingeniería en Telemática

        Proyecto de Tesis

        Desarrollo de un Sistema de Visión Artificial
        basado en Deep Learning para la Detección de
        Daños en Neumáticos.
        
        ### Licencia

        Proyecto académico desarrollado con fines educativos y de investigación.

        """, unsafe_allow_html=True
    )

# =====================================
# FOOTER
# =====================================

st.markdown("---")

st.markdown(
    """
    <div class='footer'>

    Proyecto de Tesis<br>

    Sistema Inteligente de Detección de Daños en Neumáticos<br>

    Deep Learning + ResNet50 + Grad-CAM

    </div>
    """,
    unsafe_allow_html=True
)