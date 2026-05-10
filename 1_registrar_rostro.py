import cv2
import os

# Cambia estos datos para cada persona
persona_id = 3
nombre_persona = "Guillermo MC"

# Carpeta donde se guardarán las imágenes
dataset_path = "dataset"
persona_path = os.path.join(dataset_path, f"{persona_id}_{nombre_persona}")

if not os.path.exists(persona_path):
    os.makedirs(persona_path)

# Detector de rostros Haar Cascade incluido en OpenCV
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

camara = cv2.VideoCapture(0)

contador = 0
max_fotos = 1000

print("Iniciando captura de rostro...")
print("Mira a la cámara. Presiona 'q' para salir.")

while True:
    ret, frame = camara.read()

    if not ret:
        print("No se pudo acceder a la cámara.")
        break

    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    rostros = face_cascade.detectMultiScale(
        gris,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(80, 80)
    )

    for (x, y, w, h) in rostros:
        rostro = gris[y:y+h, x:x+w]
        rostro = cv2.resize(rostro, (200, 200))

        contador += 1
        archivo = os.path.join(persona_path, f"{contador}.jpg")
        cv2.imwrite(archivo, rostro)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"Fotos: {contador}/{max_fotos}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("Registro de rostro", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    if contador >= max_fotos:
        print("Captura completada.")
        break

camara.release()
cv2.destroyAllWindows()
