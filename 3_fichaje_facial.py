import cv2
import pandas as pd
import os
from datetime import datetime

# Rutas
modelo_path = "modelo/modelo_lbph.yml"
empleados_path = "empleados.csv"
registro_path = "registros/fichaje.csv"

# Cargar empleados
empleados_df = pd.read_csv(empleados_path)
empleados = dict(zip(empleados_df["id"], empleados_df["nombre"]))

# Crear archivo de registro si no existe
if not os.path.exists(registro_path):
    df = pd.DataFrame(columns=["id", "nombre", "fecha", "hora", "tipo"])
    df.to_csv(registro_path, index=False)

# Cargar modelo
reconocedor = cv2.face.LBPHFaceRecognizer_create()
reconocedor.read(modelo_path)

# Detector de rostro
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

camara = cv2.VideoCapture(0)

print("Sistema de fichaje iniciado.")
print("Presiona 'e' para registrar ENTRADA.")
print("Presiona 's' para registrar SALIDA.")
print("Presiona 'q' para salir.")

persona_detectada = None
nombre_detectado = None

def registrar_fichaje(persona_id, nombre, tipo):
    ahora = datetime.now()
    fecha = ahora.strftime("%Y-%m-%d")
    hora = ahora.strftime("%H:%M:%S")

    nuevo_registro = pd.DataFrame([{
        "id": persona_id,
        "nombre": nombre,
        "fecha": fecha,
        "hora": hora,
        "tipo": tipo
    }])

    registros = pd.read_csv(registro_path)

    # Evitar fichajes duplicados exactos en el mismo minuto
    registros_hoy = registros[
        (registros["id"] == persona_id) &
        (registros["fecha"] == fecha) &
        (registros["tipo"] == tipo)
    ]

    if not registros_hoy.empty:
        ultima_hora = registros_hoy.iloc[-1]["hora"]
        ultima_fecha_hora = datetime.strptime(
            f"{fecha} {ultima_hora}",
            "%Y-%m-%d %H:%M:%S"
        )

        diferencia = (ahora - ultima_fecha_hora).total_seconds()

        if diferencia < 60:
            print("Registro duplicado evitado. Espera al menos 1 minuto.")
            return

    registros = pd.concat([registros, nuevo_registro], ignore_index=True)
    registros.to_csv(registro_path, index=False)

    print(f"{tipo} registrada: {nombre} - {fecha} {hora}")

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

    persona_detectada = None
    nombre_detectado = None

    for (x, y, w, h) in rostros:
        rostro = gris[y:y+h, x:x+w]
        rostro = cv2.resize(rostro, (200, 200))

        persona_id, confianza = reconocedor.predict(rostro)

        # En LBPH, menor confianza significa mejor coincidencia
        if confianza < 70:
            nombre = empleados.get(persona_id, "Desconocido")
            texto = f"{nombre} ({round(confianza, 2)})"

            persona_detectada = persona_id
            nombre_detectado = nombre

            color = (0, 255, 0)
        else:
            texto = "Desconocido"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(
            frame,
            texto,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    cv2.imshow("Sistema de fichaje facial", frame)

    tecla = cv2.waitKey(1) & 0xFF

    if tecla == ord("q"):
        break

    elif tecla == ord("e"):
        if persona_detectada is not None:
            registrar_fichaje(persona_detectada, nombre_detectado, "ENTRADA")
        else:
            print("No se detectó una persona reconocida.")

    elif tecla == ord("s"):
        if persona_detectada is not None:
            registrar_fichaje(persona_detectada, nombre_detectado, "SALIDA")
        else:
            print("No se detectó una persona reconocida.")

camara.release()
cv2.destroyAllWindows()
