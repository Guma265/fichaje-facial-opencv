# Sistema de fichaje facial con Python y OpenCV

Proyecto básico de reconocimiento facial desarrollado con Python y OpenCV para registrar entradas y salidas de personas mediante una cámara web.

## Funcionalidades

- Registro de rostros de usuarios
- Entrenamiento de un modelo de reconocimiento facial
- Identificación de personas en tiempo real
- Registro de entradas y salidas en un archivo CSV
- Prevención de registros duplicados en un intervalo corto de tiempo

## Tecnologías utilizadas

- Python
- OpenCV
- NumPy
- Pandas

## Estructura del proyecto

```text
Fichaje_Facial/
│
├── dataset/                  # Imágenes de rostros registradas
├── modelo/                   # Modelo entrenado
├── registros/                # Archivo de fichajes
│
├── empleados.csv             # Relación entre ID y nombre de empleados
├── 1_registrar_rostro.py     # Captura imágenes de un nuevo usuario
├── 2_entrenar_modelo.py      # Entrena el modelo facial
├── 3_fichaje_facial.py       # Ejecuta el sistema de fichaje
├── requirements.txt          # Dependencias del proyecto
└── README.md