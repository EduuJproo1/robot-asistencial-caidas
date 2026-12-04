import cv2
import glob

# Configuración
CHESSBOARD_SIZE = (9, 6)

# Leer las imágenes guardadas
images = glob.glob('calib_images/*.jpg')

print("=== VERIFICADOR VISUAL DE CALIBRACIÓN ===")
print("Instrucciones:")
print("- Presiona CUALQUIER TECLA para avanzar a la siguiente foto.")
print("- Presiona la tecla 'Q' para salir.")
print("=========================================")

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Buscar las esquinas exactamente como lo hizo el script de cálculo
    ret, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE, None)

    if ret:
        # DIBUJAR LAS ESQUINAS: Esto genera líneas de colores y círculos en los cruces
        cv2.drawChessboardCorners(img, CHESSBOARD_SIZE, corners, ret)
        
        # Mostrar la imagen con el diagnóstico visual
        cv2.imshow('Verificando: ' + fname, img)
        
        # Esperar a que presiones una tecla para ver la siguiente foto
        key = cv2.waitKey(0) & 0xFF
        cv2.destroyAllWindows()
        
        if key == ord('q') or key == ord('Q'):
            print("Verificación cancelada por el usuario.")
            break
    else:
        print(f"[¡ALERTA!] En la foto {fname} no se detectó el tablero correctamente.")

print("Chequeo finalizado.")
