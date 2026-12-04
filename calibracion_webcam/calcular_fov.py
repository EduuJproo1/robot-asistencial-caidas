import cv2
import numpy as np
import glob
import math

# ==========================================
# CONFIGURACIÓN DEL PATRÓN DE AJEDREZ
# ==========================================
# IMPORTANTE: Cambiar números si el tablero no tiene 9x6 esquinas INTERNAS.
# (Se cuentan los cruces donde se juntan 4 cuadrados, no los bordes del papel).
CHESSBOARD_SIZE = (9, 6) 

# Criterio de parada para refinar la precisión de los píxeles
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# Listas para almacenar puntos del mundo real (3D) y de la imagen (2D)
obj_points = []  
img_points = []  

# Preparar los puntos de objeto teóricos (0,0,0), (1,0,0), (2,0,0) ...
objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2)

# Leer todas las imágenes guardadas por tu script de captura
images = glob.glob('calib_images/*.jpg')

if len(images) == 0:
    print("Error: No se encontraron imágenes en la carpeta 'calib_images/'.")
    print("Por favor, asegúrate de correr primero el script de captura.")
    exit()

img_w, img_h = 0, 0
imagenes_validas = 0

print("Analizando imágenes ladeadas y buscando el tablero...")
for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_h, img_w = gray.shape[:2]

    # Intentar encontrar las esquinas del tablero en la foto
    ret, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE, None)

    if ret:
        obj_points.append(objp)
        # Refinar la precisión matemática de las esquinas encontradas
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        img_points.append(corners2)
        imagenes_validas += 1

print(f"\nProcesamiento listo: Se detectó el tablero en {imagenes_validas} de {len(images)} fotos.")

if imagenes_validas < 5:
    print("[!] ADVERTENCIA: OpenCV detectó el tablero en muy pocas fotos.")
    print("Si el script falla, verifica si el tamaño CHESSBOARD_SIZE coincide con el tablero")

# ==========================================
# CALIBRACIÓN Y CÁLCULO DE PARÁMETROS ÓPTICOS
# ==========================================
print("Calculando matriz intrínseca de la webcam Linkon...")
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, (img_w, img_h), None, None)

print(f"Error de reproyección (RMS): {ret:.4f} píxeles") 

if ret:
    # Extraer las distancias focales calculadas (en píxeles)
    fx = mtx[0, 0]
    fy = mtx[1, 1]
    
    # Calcular la distancia focal diagonal equivalente mediante Pitágoras
    fd = (fx + fy) / 2

    # ==========================================
    # CÁLCULO DE LOS 3 TIPOS DE FOV (Ángulos en grados)
    # ==========================================
    # Fórmula trigonométrica: FOV = 2 * arctan(Dimensión / (2 * Focal))
    fov_h = 2 * math.atan(img_w / (2 * fx)) * (180 / math.pi)
    fov_v = 2 * math.atan(img_h / (2 * fy)) * (180 / math.pi)
    
    # Para la diagonal usamos el teorema de Pitágoras sobre la resolución de la imagen
    diag_pixels = math.sqrt(img_w**2 + img_h**2)
    fov_d = 2 * math.atan(diag_pixels / (2 * fd)) * (180 / math.pi)

    # Mostrar Resultados Finales en consola
    print("\n" + "="*45)
    print(" RESULTADOS DE FOV - WEBCAM LINKON HD FULL")
    print("="*45)
    print(f"Resolución de imagen analizada: {img_w}x{img_h} píxeles")
    print(f"Distancia Focal fx (px):        {fx:.2f}")
    print(f"Distancia Focal fy (px):        {fy:.2f}")
    print("-"*45)
    print(f" FOV Horizontal (H-FOV):    {fov_h:.2f}°")
    print(f" FOV Vertical (V-FOV):      {fov_v:.2f}°")
    print(f" FOV Diagonal (D-FOV):      {fov_d:.2f}°")
    print("="*45)
else:
    print("\n[!] Error crítico: OpenCV no pudo resolver las ecuaciones de calibración.")
