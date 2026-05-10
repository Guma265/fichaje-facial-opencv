import cv2
import os
import numpy as np

dataset_path = "dataset"
modelo_path = "modelo/modelo_lbph.yml"

reconocedor = cv2.face.LBPHFaceRecognizer_create()

rostros = []
ids = []

print("Leyendo imágenes del dataset...")

for carpeta in os.listdir(dataset_path):
    carpeta_path = os.path.join(dataset_path, carpeta)

    if not os.path.isdir(carpeta_path):
        continue

    # La carpeta debe tener formato: ID_Nombre
    persona_id = int(carpeta.split("_")[0])

    for archivo in os.listdir(carpeta_path):
        if archivo.endswith(".jpg") or archivo.endswith(".png"):
            imagen_path = os.path.join(carpeta_path, archivo)
            imagen = cv2.imread(imagen_path, cv2.IMREAD_GRAYSCALE)

            if imagen is None:
                continue

            rostros.append(imagen)
            ids.append(persona_id)

if len(rostros) == 0:
    print("No hay imágenes para entrenar.")
    exit()

print("Entrenando modelo...")
reconocedor.train(rostros, np.array(ids))
reconocedor.write(modelo_path)

print(f"Modelo guardado en: {modelo_path}")
