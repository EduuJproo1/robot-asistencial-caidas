import cv2
import os

# Crear la carpeta para guardar las imágenes si no existe
OUTPUT_DIR = "calib_images"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# SOLUCIÓN PARA RASPBERRY PI 5: Forzar el backend V4L2 explicitamente
# Si el índice 0 no funciona, prueba cambiando a 1 o 2 (ej. cv2.VideoCapture(1, cv2.CAP_V4L2))
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

# Configurar el formato a MJPEG (vital para resoluciones altas en Raspberry Pi vía USB)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

# Forzar resolución
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Verificar si abrió correctamente después de los cambios de backend
if not cap.isOpened():
    print("\nError: No se pudo abrir la webcam con el índice 0.")
    print("Intentando con el índice 1 por si acaso...")
    cap = cv2.VideoCapture(1, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

if not cap.isOpened():
    print("\n[!] CRÍTICO: No se puede acceder a la webcam en ningún índice.")
    print("Asegúrate de que la cámara esté bien conectada al puerto USB (preferiblemente los azules USB 3.0).")
    exit()

print("=== CAPTURA DE IMÁGENES PARA CALIBRACIÓN ===")
print("Instrucciones:")
print("1. Muestra el tablero de ajedrez a la cámara.")
print("2. Presiona la tecla 'S' (Save) para tomar una foto.")
print("3. Cambia el ángulo, distancia y posición del tablero y toma otra.")
print("4. Presiona la tecla 'Q' (Quit) para salir")
print("============================================")

img_counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Se perdió el flujo de video de la webcam.")
        break

    # Mostrar el video en tiempo real
    cv2.imshow("Webcam Linkon - Captura de Calibracion", frame)

    key = cv2.waitKey(1) & 0xFF

    # Si presionas 's', se guarda la foto
    if key == ord('s') or key == ord('S'):
        img_name = os.path.join(OUTPUT_DIR, f"calib_img_{img_counter}.jpg")
        cv2.imwrite(img_name, frame)
        print(f"Foto guardada: {img_name}")
        img_counter += 1

    # Si presionas 'q', se cierra el programa
    elif key == ord('q') or key == ord('Q'):
        print("Captura finalizada.")
        break

cap.release()
cv2.destroyAllWindows()
