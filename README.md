# Sistema Inteligente de Detección de Daños en Neumáticos

## Descripción

Sistema desarrollado como proyecto de tesis para la detección automática de daños en neumáticos utilizando técnicas de Visión Artificial y Deep Learning.

El sistema emplea una red neuronal convolucional ResNet50 entrenada para identificar los siguientes estados:

* GOOD (Neumático en buen estado)
* BULGE (Abultamiento)
* CRACK (Grietas)
* WEAR (Desgaste)

Además, incorpora técnicas de explicabilidad mediante Grad-CAM para visualizar las regiones utilizadas por la inteligencia artificial durante la clasificación.

---

## Características

* Detección automática de daños en neumáticos.
* Captura de imágenes mediante cámara.
* Carga de imágenes desde archivos.
* Visualización Grad-CAM.
* Generación de reportes PDF.
* Historial de análisis.
* Interfaz web desarrollada con Streamlit.
* Compatible con dispositivos móviles.

---

## Tecnologías Utilizadas

* Python
* TensorFlow
* ResNet50
* Streamlit
* NumPy
* Pandas
* OpenCV
* Matplotlib
* ReportLab
* Grad-CAM

---

## Estructura del Proyecto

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

└── documentos/

---

## Instalación

### 1. Clonar el proyecto

git clone URL_DEL_PROYECTO

### 2. Ingresar al directorio

cd Proyecto_Tesis

### 3. Instalar dependencias

pip install -r requirements.txt

---

## Ejecución

Ejecutar el sistema mediante:

streamlit run app.py

Posteriormente abrir en el navegador:

http://localhost:8501

---

## Funcionamiento

1. Seleccionar una imagen o capturar una fotografía.
2. El sistema procesa la imagen.
3. Se ejecuta la clasificación mediante ResNet50.
4. Se muestra la predicción y nivel de confianza.
5. Se genera la visualización Grad-CAM.
6. El usuario puede generar un reporte PDF.

---

## Dataset

El modelo fue entrenado utilizando imágenes de neumáticos clasificadas en cuatro categorías:

* GOOD
* BULGE
* CRACK
* WEAR

---

## Autores

CONTRERAS REYES EDLI VICTORIA
ROMERO ORELLANA CRISTHIAN JACINTO

Ingeniería en Telemática

Proyecto de Tesis

Desarrollo de un Sistema de Visión Artificial basado en Deep Learning para la Detección de Daños en Neumáticos.

---

## Licencia

Proyecto académico desarrollado con fines educativos y de investigación.
