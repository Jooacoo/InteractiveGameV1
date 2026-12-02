"""
Idea general del programa:
    1) La cámara captura frames de video.
    2) MediaPipe detecta las manos y sus 21 puntos (landmarks) por mano.
    3) Con esos puntos armamos un "portal" (un polígono) entre las manos,
       y adentro de ese polígono se aplica un filtro visual (blanco y negro,
       termico, glitch, etc).
    4) Ciertos gestos disparan acciones: pellizco -> cambia de filtro,
       puño con las dos manos -> cambia de modo 2D/3D,
       seña de "OK" -> hace llover bolitas con el logo desde arriba.
    5) Todo el dibujo extra (partículas, bolitas, logo, texto informativo)
       se agrega encima del frame antes de mostrarlo en pantalla.

Convención de nombres: todo en español para que sea más fácil de leer,
salvo términos de las librerías externas (cv2, mediapipe, numpy) que
mantienen sus nombres originales en inglés porque son parte de su API.
"""

from dataclasses import dataclass, field
import os
import random
import time
from typing import Dict, List, Tuple, Callable

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
import numpy as np


# Carpeta donde vive este script. La usamos para que las imágenes de
# assets/ se encuentren siempre, sin importar desde qué carpeta se
# ejecute "python Retrolens.py" en la terminal.
CARPETA_SCRIPT = os.path.dirname(os.path.abspath(__file__))


def resolver_ruta_recurso(ruta: str) -> str:
    """Convierte una ruta relativa (ej. 'assets/logo.png') en una ruta
    absoluta, tomando como base la carpeta de este script. Si la ruta
    ya es absoluta, la deja igual."""
    if os.path.isabs(ruta):
        return ruta
    return os.path.join(CARPETA_SCRIPT, ruta)


@dataclass
class ConfiguracionPipeline:
    """Todos los numeros del programa estan acá, para poder
    tunearlos sin tener que buscar dentro de la lógica de cada función."""

    # --- Cámara y tamaño de procesamiento ---
    indice_camara: int = 0
    ancho_frame: int = 960
    alto_frame: int = 540

    # --- Gestos existentes: pellizco (cambia filtro) y puño (modo 2D/3D) ---
    umbral_pinch_px: float = 45.0
    cooldown_filtro_seg: float = 0.15
    cooldown_modo_seg: float = 1.2
    umbral_distancia_puño_px: float = 80.0

    # --- Partículas que salen del borde del portal ---
    particulas_por_generacion: int = 4
    max_particulas: int = 260

    # --- Logos de empresas en la esquina (abajo a la izquierda) ---
    # Se cargan TODAS las imágenes de esta carpeta (png, jpg, jpeg, webp, bmp)
    # en orden alfabético. Si hay más de una, van rotando solas cada
    # 'segundos_por_logo' con una transición glitch. Si hay una sola, queda
    # fija y sin efecto.
    carpeta_logos: str = "assets/logos"
    segundos_por_logo: float = 5.0
    duracion_glitch_seg: float = 0.6
    # Respaldo: si la carpeta no existe o está vacía, se usa este logo.
    ruta_logo: str = "assets/chalintech_logo.png"
    ancho_logo: int = 170
    margen_logo_px: int = 16

    # --- Segundo logo fijo, en la esquina de abajo a la derecha ---
    # Para activarlo: poné la ruta de la imagen acá (por ejemplo
    # "assets/otro_logo.png") y listo. Si la dejás vacía o el archivo
    # no existe, el programa simplemente no dibuja nada ahí, sin romperse.
    ruta_logo_secundario: str = ""
    ancho_logo_secundario: int = 170
    margen_logo_secundario_px: int = 16

    # --- Modelo de detección de manos (API nueva de MediaPipe 1.x) ---
    # Hay que descargarlo una vez en la Pi (ver instrucciones), se guarda
    # en assets/ junto con las demás imágenes del proyecto.
    ruta_modelo_manos: str = "assets/hand_landmarker.task"

    # --- Esferas del logo, con el gesto "OK" 👌 ---
    # Se cargan TODAS las imágenes de esta carpeta como bolitas; cada una
    # que nace elige una al azar, así caen mezcladas.
    carpeta_sprites_bolitas: str = "assets/bolitas"
    # Respaldo: si la carpeta no existe o está vacía, se usa esta lista.
    rutas_sprites_bolitas: List[str] = field(
        default_factory=lambda: [
            "assets/chalintech_icon.png",
            "assets/EkoLogo.png",
        ]
    )
    cooldown_gesto_ok_seg: float = 0.12
    umbral_pinch_ok_px: float = 40.0
    bolitas_por_generacion: int = 6
    max_bolitas: int = 60
    gravedad_bolitas_px_s2: float = 420.0
    # Tamaño (en píxeles) que puede tener cada bolita al nacer, elegido al
    # azar entre estos dos valores. Para hacerlas más grandes o más chicas,
    # solo hay que cambiar estos dos números.
    tamaño_min_bolita_px: int = 70
    tamaño_max_bolita_px: int = 100
    # Qué tan arriba del borde superior aparecen (para que "entren" a cuadro
    # ya cayendo, en vez de aparecer de golpe pegadas al borde).
    margen_superior_spawn_px: float = 40.0


# Color (BGR, formato que usa OpenCV) asociado a cada filtro. Se usa para
# teñir las partículas del borde del portal según el filtro activo.
COLORES_FILTROS: Dict[str, Tuple[int, int, int]] = {
    "tono-dual": (255, 140, 10),
    "termico": (0, 69, 255),
    "boceto": (210, 210, 210),
    "pixelado": (255, 0, 255),
    "glitch": (0, 255, 255),
    "invertido": (255, 255, 255),
    "canal-rojo": (0, 0, 255),
    "bordes": (0, 255, 0),
    "desenfoque": (180, 130, 255),
    "caricatura": (255, 200, 0),
    "onda-arcoiris": (255, 0, 150),
}


def cargar_imagen_rgba(ruta: str):
    """Carga una imagen y le asegura un canal alpha (transparencia).
    Si la imagen no tenía alpha, le agrega uno totalmente opaco.
    Si el archivo no existe, avisa por consola y devuelve None en vez
    de romper el programa (el elemento visual simplemente no se dibuja).
    La ruta se resuelve siempre relativa a la carpeta del script."""
    if not ruta:
        return None  # ruta vacía = ese logo está desactivado a propósito
    ruta_resuelta = resolver_ruta_recurso(ruta)
    img = cv2.imread(ruta_resuelta, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"[AVISO] No se encontró la imagen '{ruta_resuelta}'. Se omite ese elemento visual.")
        return None
    if img.ndim == 2:  # imagen en escala de grises -> pasamos a color
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 3:  # sin canal alpha -> le agregamos uno opaco (255)
        alpha = np.full(img.shape[:2], 255, dtype=np.uint8)
        img = cv2.merge([img[:, :, 0], img[:, :, 1], img[:, :, 2], alpha])
    return img


EXTENSIONES_IMAGEN = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def listar_imagenes_carpeta(carpeta: str) -> List[str]:
    """Devuelve las rutas de todas las imágenes de una carpeta, ordenadas
    alfabéticamente. Si la carpeta no existe o está vacía devuelve una
    lista vacía (sin romper el programa)."""
    if not carpeta:
        return []
    carpeta_resuelta = resolver_ruta_recurso(carpeta)
    if not os.path.isdir(carpeta_resuelta):
        return []
    nombres = sorted(n for n in os.listdir(carpeta_resuelta) if n.lower().endswith(EXTENSIONES_IMAGEN))
    return [os.path.join(carpeta_resuelta, n) for n in nombres]


def superponer_logo(
    frame: np.ndarray,
    logo_rgba,
    ancho_objetivo: int = 170,
    margen_px: int = 16,
    esquina: str = "arriba-derecha",
) -> np.ndarray:
    """Dibuja un logo (con transparencia) pegado en una esquina del frame.
    'esquina' puede ser cualquiera de estas cuatro:
    "arriba-derecha", "arriba-izquierda", "abajo-derecha", "abajo-izquierda"."""
    if logo_rgba is None:
        return frame

    alto_frame, ancho_frame = frame.shape[:2]
    escala = ancho_objetivo / logo_rgba.shape[1]
    alto_objetivo = max(1, int(logo_rgba.shape[0] * escala))
    if ancho_objetivo <= 0 or alto_objetivo <= 0:
        return frame

    logo_redimensionado = cv2.resize(logo_rgba, (ancho_objetivo, alto_objetivo), interpolation=cv2.INTER_AREA)

    if "izquierda" in esquina:
        x0 = margen_px
        x1 = x0 + ancho_objetivo
    else:  # "derecha"
        x1 = ancho_frame - margen_px
        x0 = x1 - ancho_objetivo

    if "abajo" in esquina:
        y1 = alto_frame - margen_px
        y0 = y1 - alto_objetivo
    else:  # "arriba"
        y0 = margen_px
        y1 = y0 + alto_objetivo

    if x0 < 0 or y0 < 0 or x1 > ancho_frame or y1 > alto_frame:
        return frame  # el logo no entra en el frame con este tamaño/margen

    roi = frame[y0:y1, x0:x1]
    logo_bgr = logo_redimensionado[:, :, :3].astype(np.float32)
    alpha = logo_redimensionado[:, :, 3:4].astype(np.float32) / 255.0
    mezcla = logo_bgr * alpha + roi.astype(np.float32) * (1.0 - alpha)
    frame[y0:y1, x0:x1] = mezcla.astype(np.uint8)
    return frame


class CarruselLogos:
    """Rota entre varios logos con una transición estilo glitch.
    - Todos los logos se acomodan en una misma "caja" del mismo tamaño
      (centrados, sin deformarse), para que la transición no salte.
    - Con 1 solo logo no hay rotación ni efecto.
    - Con 2 o más: se muestra cada uno 'segundos_por_logo' y después se
      hace el glitch (franjas desplazadas, canales RGB separados y líneas
      de ruido) durante 'duracion_glitch_seg' hasta que aparece el siguiente."""

    def __init__(self, rutas: List[str], ancho_objetivo: int, segundos_por_logo: float = 5.0, duracion_glitch_seg: float = 0.6):
        logos = [cargar_imagen_rgba(r) for r in rutas]
        logos = [l for l in logos if l is not None]
        self.segundos_por_logo = segundos_por_logo
        self.duracion_glitch_seg = max(0.05, duracion_glitch_seg)
        self._logos = self._normalizar(logos, ancho_objetivo)
        self._indice = 0
        self._t_ref = time.time()  # inicio del logo actual (o de la transición)
        self._en_transicion = False

    @staticmethod
    def _normalizar(logos: list, ancho: int) -> list:
        """Mete todos los logos en lienzos RGBA del mismo tamaño."""
        if not logos:
            return []
        altos_a_ancho_completo = [int(l.shape[0] * ancho / l.shape[1]) for l in logos]
        alto_caja = max(1, min(max(altos_a_ancho_completo), ancho))  # tope: caja cuadrada
        normalizados = []
        for l in logos:
            escala = min(ancho / l.shape[1], alto_caja / l.shape[0])
            nw, nh = max(1, int(l.shape[1] * escala)), max(1, int(l.shape[0] * escala))
            chico = cv2.resize(l, (nw, nh), interpolation=cv2.INTER_AREA)
            lienzo = np.zeros((alto_caja, ancho, 4), dtype=np.uint8)
            x0, y0 = (ancho - nw) // 2, (alto_caja - nh) // 2
            lienzo[y0 : y0 + nh, x0 : x0 + nw] = chico
            normalizados.append(lienzo)
        return normalizados

    @property
    def cantidad(self) -> int:
        return len(self._logos)

    def imagen_actual(self, ahora: float):
        """Devuelve la imagen RGBA a dibujar en este instante (o None si no
        hay ningún logo cargado)."""
        if not self._logos:
            return None
        if len(self._logos) == 1:
            return self._logos[0]

        if not self._en_transicion:
            if ahora - self._t_ref < self.segundos_por_logo:
                return self._logos[self._indice]
            self._en_transicion = True
            self._t_ref = ahora

        progreso = (ahora - self._t_ref) / self.duracion_glitch_seg
        siguiente = (self._indice + 1) % len(self._logos)
        if progreso >= 1.0:
            self._indice = siguiente
            self._en_transicion = False
            self._t_ref = ahora
            return self._logos[self._indice]
        return self._componer_glitch(self._logos[self._indice], self._logos[siguiente], progreso)

    @staticmethod
    def _componer_glitch(a: np.ndarray, b: np.ndarray, progreso: float) -> np.ndarray:
        """Mezcla el logo saliente (a) con el entrante (b). Al principio
        casi todas las franjas son de 'a', al final casi todas de 'b', y la
        intensidad del desorden es máxima en la mitad de la transición."""
        h, w = a.shape[:2]
        intensidad = float(np.sin(np.pi * progreso))  # 0 -> 1 -> 0

        # 1) Franjas horizontales: cada una sale de 'a' o 'b' y se corre de lado.
        salida = np.empty_like(a)
        y = 0
        while y < h:
            y1 = min(h, y + random.randint(2, max(3, h // 6)))
            fuente = b if random.random() < progreso else a
            franja = fuente[y:y1]
            if random.random() < intensidad * 0.8:
                desplazamiento = int(random.randint(-(w // 3), w // 3) * intensidad)
                franja = np.roll(franja, desplazamiento, axis=1)
            salida[y:y1] = franja
            y = y1

        # 2) Separación de canales (efecto aberración cromática RGB).
        d = int(1 + intensidad * 8)
        blue, green, red, alpha = cv2.split(salida)
        red = np.roll(red, d, axis=1)
        blue = np.roll(blue, -d, axis=1)
        alpha = np.maximum(alpha, np.maximum(np.roll(alpha, d, axis=1), np.roll(alpha, -d, axis=1)))
        salida = cv2.merge([blue, green, red, alpha])

        # 3) Algunas líneas finas de ruido de colores.
        for _ in range(int(1 + intensidad * 3)):
            ly = random.randint(0, h - 1)
            lx0 = random.randint(0, w - 1)
            lx1 = min(w, lx0 + random.randint(max(1, w // 6), max(2, w // 2)))
            salida[ly : ly + 1, lx0:lx1, :3] = np.random.randint(0, 255, (1, lx1 - lx0, 3), dtype=np.uint8)
            salida[ly : ly + 1, lx0:lx1, 3] = 255
        return salida


class BancoDeFiltros:
    """Cada método recibe un recorte de imagen (ROI = región de interés,
    lo que está adentro del portal) y devuelve esa misma región ya
    procesada con un efecto visual distinto."""

    @staticmethod
    def tono_dual(roi: np.ndarray) -> np.ndarray:
        gris = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, mascara = cv2.threshold(gris, 110, 255, cv2.THRESH_BINARY)
        salida = np.zeros_like(roi)
        salida[mascara == 255] = (10, 140, 255)
        salida[mascara == 0] = (180, 30, 220)
        return salida

    @staticmethod
    def termico(roi: np.ndarray) -> np.ndarray:
        gris = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return cv2.applyColorMap(gris, cv2.COLORMAP_JET)

    @staticmethod
    def boceto(roi: np.ndarray) -> np.ndarray:
        gris = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        invertido = 255 - gris
        difuminado = cv2.GaussianBlur(invertido, (21, 21), 0)
        boceto = cv2.divide(gris, 255 - difuminado, scale=256)
        return cv2.cvtColor(boceto, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def pixelado(roi: np.ndarray, tamaño_bloque: int = 14) -> np.ndarray:
        h, w = roi.shape[:2]
        if h < 2 or w < 2:
            return roi
        chica = cv2.resize(roi, (max(1, w // tamaño_bloque), max(1, h // tamaño_bloque)), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(chica, (w, h), interpolation=cv2.INTER_NEAREST)

    @staticmethod
    def glitch(roi: np.ndarray) -> np.ndarray:
        h, w = roi.shape[:2]
        if h < 2 or w < 2:
            return roi
        b, g, r = cv2.split(roi)
        desplazamiento = random.randint(4, 12)
        r = np.roll(r, desplazamiento, axis=1)
        b = np.roll(b, -desplazamiento, axis=1)
        salida = cv2.merge([b, g, r])
        for _ in range(2):
            y = random.randint(0, h - 1)
            salida[y : y + 1, :] = np.random.randint(0, 255, (1, w, 3), dtype=np.uint8)
        return salida

    @staticmethod
    def invertido(roi: np.ndarray) -> np.ndarray:
        return 255 - roi

    @staticmethod
    def canal_rojo(roi: np.ndarray) -> np.ndarray:
        b, g, r = cv2.split(roi)
        ceros = np.zeros_like(b)
        return cv2.merge([ceros, ceros, r])

    @staticmethod
    def bordes(roi: np.ndarray) -> np.ndarray:
        gris = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        bordes = cv2.Canny(gris, 60, 150)
        coloreado = cv2.applyColorMap(bordes, cv2.COLORMAP_SUMMER)
        return cv2.bitwise_and(coloreado, coloreado, mask=bordes)

    @staticmethod
    def desenfoque(roi: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(roi, (25, 25), 0)

    @staticmethod
    def caricatura(roi: np.ndarray) -> np.ndarray:
        gris = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gris_suave = cv2.medianBlur(gris, 5)
        bordes = cv2.adaptiveThreshold(gris_suave, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9)
        color = cv2.bilateralFilter(roi, 9, 250, 250)
        return cv2.bitwise_and(color, cv2.cvtColor(bordes, cv2.COLOR_GRAY2BGR))

    @staticmethod
    def onda_arcoiris(roi: np.ndarray) -> np.ndarray:
        h, w = roi.shape[:2]
        t = time.time() * 5.0
        coords_x, coords_y = np.meshgrid(np.arange(w), np.arange(h))
        patron = np.sin((coords_x + coords_y) * 0.05 + t) * 127 + 128
        arcoiris = cv2.applyColorMap(patron.astype(np.uint8), cv2.COLORMAP_HSV)
        return cv2.addWeighted(roi, 0.3, arcoiris, 0.7, 0)


class UtilidadesGeometria:
    """Funciones de geometría/matemática usadas para interpretar los
    landmarks de las manos que devuelve MediaPipe (puntos normalizados
    entre 0 y 1, que multiplicamos por el ancho/alto para tener píxeles)."""

    @staticmethod
    def distancia_euclidiana(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
        return float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))

    @staticmethod
    def es_puño_cerrado(landmarks, w: int, h: int, umbral: float) -> bool:
        """Un puño cerrado tiene las puntas de los dedos (tips) muy cerca
        de la muñeca, comparado con una mano abierta."""
        muñeca = np.array([landmarks[0].x * w, landmarks[0].y * h])
        puntas = [8, 12, 16, 20]  # índice, medio, anular, meñique
        distancias = [np.linalg.norm(np.array([landmarks[t].x * w, landmarks[t].y * h]) - muñeca) for t in puntas]
        return float(np.mean(distancias)) < umbral

    @staticmethod
    def esta_mano_rotada(pulgar: Tuple[int, int], indice: Tuple[int, int]) -> bool:
        dx, dy = indice[0] - pulgar[0], indice[1] - pulgar[1]
        return (dy > 25) or (abs(dx) > abs(dy) * 1.1)

    @staticmethod
    def ordenar_cuadrilatero_limpio(pts: List[Tuple[int, int]]) -> np.ndarray:
        arr = np.array(pts, dtype=np.float32)
        ordenado_x = arr[np.argsort(arr[:, 0]), :]
        izquierda = ordenado_x[:2, :][np.argsort(ordenado_x[:2, 1]), :]
        derecha = ordenado_x[2:, :][np.argsort(ordenado_x[2:, 1]), :]
        return np.array([izquierda[0], derecha[0], derecha[1], izquierda[1]], dtype=np.int32)

    @staticmethod
    def _esta_dedo_extendido(landmarks, id_punta: int, id_nudillo: int, id_muñeca: int = 0) -> bool:
        """Un dedo está extendido si su punta está más lejos de la muñeca
        que su nudillo intermedio (pip). Es una aproximación simple pero
        robusta, sin depender de la orientación exacta de la mano."""
        muñeca = np.array([landmarks[id_muñeca].x, landmarks[id_muñeca].y])
        punta = np.array([landmarks[id_punta].x, landmarks[id_punta].y])
        nudillo = np.array([landmarks[id_nudillo].x, landmarks[id_nudillo].y])
        return float(np.linalg.norm(punta - muñeca)) > float(np.linalg.norm(nudillo - muñeca))

    @staticmethod
    def es_señal_ok(landmarks, w: int, h: int, umbral_pinch_px: float) -> bool:
        """Gesto 'OK' 👌: pulgar e índice tocándose (forman el círculo),
        y los otros tres dedos (medio, anular, meñique) extendidos."""
        punta_pulgar = (landmarks[4].x * w, landmarks[4].y * h)
        punta_indice = (landmarks[8].x * w, landmarks[8].y * h)
        esta_pellizcado = UtilidadesGeometria.distancia_euclidiana(punta_pulgar, punta_indice) < umbral_pinch_px

        medio_extendido = UtilidadesGeometria._esta_dedo_extendido(landmarks, 12, 10)
        anular_extendido = UtilidadesGeometria._esta_dedo_extendido(landmarks, 16, 14)
        meñique_extendido = UtilidadesGeometria._esta_dedo_extendido(landmarks, 20, 18)

        return esta_pellizcado and medio_extendido and anular_extendido and meñique_extendido

    @staticmethod
    def ordenar_cuadrilatero_moño(pts: List[Tuple[int, int]]) -> np.ndarray:
        arr = np.array(pts, dtype=np.float32)
        ordenado_x = arr[np.argsort(arr[:, 0]), :]
        izquierda = ordenado_x[:2, :][np.argsort(ordenado_x[:2, 1]), :]
        derecha = ordenado_x[2:, :][np.argsort(ordenado_x[2:, 1]), :]
        return np.array([izquierda[0], derecha[1], derecha[0], izquierda[1]], dtype=np.int32)


@dataclass
class Particula:
    """Una chispa individual del borde del portal."""
    x: float
    y: float
    vx: float
    vy: float
    vida: float
    vida_maxima: float
    color: Tuple[int, int, int]
    tamaño: float


class SistemaParticulas:
    """Genera y anima chispas que nacen en el borde del polígono del
    portal y se van apagando (fade) hasta desaparecer."""

    def __init__(self, max_particulas: int = 260):
        self.particulas: List[Particula] = []
        self.max_particulas = max_particulas

    def generar_en_borde(self, poligono: np.ndarray, color: Tuple[int, int, int], cantidad: int) -> None:
        n = len(poligono)
        if n < 2:
            return
        for _ in range(cantidad):
            if len(self.particulas) >= self.max_particulas:
                break
            i = random.randint(0, n - 1)
            p1, p2 = poligono[i], poligono[(i + 1) % n]
            t = random.random()
            x = p1[0] + (p2[0] - p1[0]) * t
            y = p1[1] + (p2[1] - p1[1]) * t

            # Vector normal al borde (perpendicular), para que la partícula
            # salga "hacia afuera" del portal en vez de quedarse pegada.
            borde_dx, borde_dy = float(p2[0] - p1[0]), float(p2[1] - p1[1])
            nx, ny = -borde_dy, borde_dx
            norma = float(np.hypot(nx, ny)) or 1.0
            nx, ny = nx / norma, ny / norma

            velocidad = random.uniform(25.0, 70.0)
            variacion_x = random.uniform(-15.0, 15.0)
            variacion_y = random.uniform(-15.0, 15.0)
            vida = random.uniform(0.35, 0.75)

            self.particulas.append(
                Particula(
                    x=float(x),
                    y=float(y),
                    vx=nx * velocidad + variacion_x,
                    vy=ny * velocidad + variacion_y,
                    vida=vida,
                    vida_maxima=vida,
                    color=color,
                    tamaño=random.uniform(2.0, 4.5),
                )
            )

    def actualizar(self, dt: float) -> None:
        vivas: List[Particula] = []
        for p in self.particulas:
            p.vida -= dt
            if p.vida <= 0:
                continue
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vx *= 0.94  # fricción: van frenando de a poco
            p.vy *= 0.94
            vivas.append(p)
        self.particulas = vivas

    def dibujar(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        for p in self.particulas:
            if not (0 <= p.x < w and 0 <= p.y < h):
                continue
            alpha = max(0.0, min(1.0, p.vida / p.vida_maxima))
            radio = max(1, int(round(p.tamaño * alpha + 1)))
            color_brillo = tuple(int(min(255, c * alpha + 25)) for c in p.color)
            cv2.circle(frame, (int(p.x), int(p.y)), radio, color_brillo, -1, lineType=cv2.LINE_AA)


@dataclass
class BolitaLogo:
    """Una bolita individual con la imagen del logo, cayendo por gravedad.
    indice_sprite guarda CUÁL imagen le tocó a esta bolita en particular
    (elegida al azar al nacer), para que puedan caer varias distintas
    mezcladas al mismo tiempo en vez de una sola imagen para todas."""
    x: float
    y: float
    vx: float
    vy: float
    tamaño: int
    rotacion: float
    velocidad_rotacion: float
    vida: float
    indice_sprite: int = 0


class SistemaBolitasLogo:
    """Hace llover bolitas con la imagen del logo, con física simple
    (gravedad + rotación). Soporta varias imágenes de sprite y permite
    cambiar la que está en uso en cualquier momento (tecla 'B' en main),
    igual de fácil que cambiar el logo de la esquina."""

    def __init__(self, rutas_sprites: List[str], gravedad_px_s2: float = 420.0, max_bolitas: int = 60):
        # Cargamos todas las imágenes disponibles una sola vez al inicio.
        self._sprites = [cargar_imagen_rgba(ruta) for ruta in rutas_sprites]
        self._sprites = [s for s in self._sprites if s is not None]  # descartamos las que no se pudieron cargar
        self._indice_sprite_actual = 0
        self.gravedad_px_s2 = gravedad_px_s2
        self.max_bolitas = max_bolitas
        self.bolitas: List[BolitaLogo] = []

    @property
    def sprite_actual(self):
        """Devuelve la imagen que se está usando ahora para las bolitas,
        o None si no se pudo cargar ninguna. Ya no se usa para elegir con
        qué imagen nace cada bolita (eso ahora es al azar, ver
        generar_desde_arriba), pero queda por si se necesita en otro lado."""
        if not self._sprites:
            return None
        return self._sprites[self._indice_sprite_actual]

    def siguiente_sprite(self) -> None:
        """Cambia cuál es la imagen 'actual' (cíclico). Ya no hace falta
        para que las bolitas se mezclen (eso pasa solo), pero se deja por
        si en algún momento se quiere volver a usar."""
        if self._sprites:
            self._indice_sprite_actual = (self._indice_sprite_actual + 1) % len(self._sprites)

    def generar_desde_arriba(
        self,
        cantidad: int,
        ancho_frame: int,
        margen_superior_px: float,
        tamaño_min_px: int = 18,
        tamaño_max_px: int = 34,
    ) -> None:
        """Crea bolitas nuevas repartidas en el ancho del frame, apareciendo
        apenas arriba del borde superior (no desde la mano ni el dedo).
        tamaño_min_px/tamaño_max_px controlan qué tan grandes o chicas
        salen (ver ConfiguracionPipeline para cambiarlos fácil). Cada
        bolita nueva elige al azar, de forma independiente, cuál de las
        imágenes de rutas_sprites_bolitas le toca: así caen todas
        mezcladas juntas en vez de una sola imagen por tanda."""
        if not self._sprites:
            return
        for _ in range(cantidad):
            if len(self.bolitas) >= self.max_bolitas:
                break
            vida = random.uniform(3.5, 5.0)
            self.bolitas.append(
                BolitaLogo(
                    x=random.uniform(0.0, float(ancho_frame)),
                    y=-random.uniform(5.0, margen_superior_px),
                    vx=random.uniform(-25.0, 25.0),
                    vy=random.uniform(40.0, 90.0),  # ya entran cayendo, no arrancan de cero
                    tamaño=random.randint(tamaño_min_px, tamaño_max_px),
                    rotacion=random.uniform(0.0, 360.0),
                    velocidad_rotacion=random.uniform(-180.0, 180.0),
                    vida=vida,
                    indice_sprite=random.randrange(len(self._sprites)),
                )
            )

    def actualizar(self, dt: float, alto_frame: int) -> None:
        vivas: List[BolitaLogo] = []
        for b in self.bolitas:
            b.vida -= dt
            # se eliminan si se acaba su "vida" o si ya cayeron fuera de cuadro
            if b.vida <= 0 or b.y - b.tamaño > alto_frame:
                continue
            b.vy += self.gravedad_px_s2 * dt
            b.x += b.vx * dt
            b.y += b.vy * dt
            b.rotacion += b.velocidad_rotacion * dt
            vivas.append(b)
        self.bolitas = vivas

    def dibujar(self, frame: np.ndarray) -> None:
        if not self._sprites or not self.bolitas:
            return
        alto_frame, ancho_frame = frame.shape[:2]

        for b in self.bolitas:
            # Cada bolita usa la imagen que le tocó al nacer (indice_sprite),
            # no una sola imagen compartida por todas.
            indice = b.indice_sprite if b.indice_sprite < len(self._sprites) else 0
            sprite = self._sprites[indice]
            tamaño = max(6, int(b.tamaño))
            sprite_redim = cv2.resize(sprite, (tamaño, tamaño), interpolation=cv2.INTER_AREA)
            matriz_rotacion = cv2.getRotationMatrix2D((tamaño / 2, tamaño / 2), b.rotacion, 1.0)
            sprite_rotado = cv2.warpAffine(
                sprite_redim, matriz_rotacion, (tamaño, tamaño),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
            )

            x0, y0 = int(b.x - tamaño / 2), int(b.y - tamaño / 2)
            x1, y1 = x0 + tamaño, y0 + tamaño
            x0c, y0c = max(0, x0), max(0, y0)
            x1c, y1c = min(ancho_frame, x1), min(alto_frame, y1)
            if x1c <= x0c or y1c <= y0c:
                continue  # la bolita está totalmente fuera del frame

            recorte_sprite = sprite_rotado[y0c - y0 : y0c - y0 + (y1c - y0c), x0c - x0 : x0c - x0 + (x1c - x0c)]
            roi = frame[y0c:y1c, x0c:x1c]

            alpha = recorte_sprite[:, :, 3:4].astype(np.float32) / 255.0
            mezcla = recorte_sprite[:, :, :3].astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
            frame[y0c:y1c, x0c:x1c] = mezcla.astype(np.uint8)


class ProcesadorPortal:
    """El corazón del programa: recibe cada frame de cámara, detecta las
    manos, arma el portal, aplica el filtro activo y dibuja todos los
    efectos extra (partículas, bolitas, logo, texto)."""

    def __init__(self, config: ConfiguracionPipeline):
        self.config = config

        # Diccionario nombre-de-filtro -> función que lo aplica.
        self.filtros: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
            "tono-dual": BancoDeFiltros.tono_dual,
            "termico": BancoDeFiltros.termico,
            "boceto": BancoDeFiltros.boceto,
            "pixelado": BancoDeFiltros.pixelado,
            "glitch": BancoDeFiltros.glitch,
            "invertido": BancoDeFiltros.invertido,
            "canal-rojo": BancoDeFiltros.canal_rojo,
            "bordes": BancoDeFiltros.bordes,
            "desenfoque": BancoDeFiltros.desenfoque,
            "caricatura": BancoDeFiltros.caricatura,
            "onda-arcoiris": BancoDeFiltros.onda_arcoiris,
        }
        self.claves_filtros = list(self.filtros.keys())
        self.indice_filtro_activo = 0
        self.modo_3d = False

        # Marcas de tiempo para los "cooldowns" de cada gesto (evitan que
        # un gesto sostenido dispare la acción decenas de veces por segundo).
        self.ultimo_cambio_filtro = 0.0
        self.ultimo_cambio_modo = 0.0
        self.ultimo_spawn_ok = 0.0
        self.ultimo_tiempo_frame = time.time()
        self.ultimo_timestamp_ms = 0

        # Efectos visuales extra, cada uno en su propia clase/función.
        self.sistema_particulas = SistemaParticulas(max_particulas=config.max_particulas)
        rutas_logos = listar_imagenes_carpeta(config.carpeta_logos) or ([config.ruta_logo] if config.ruta_logo else [])
        self.carrusel_logos = CarruselLogos(
            rutas_logos, config.ancho_logo, config.segundos_por_logo, config.duracion_glitch_seg
        )
        self.logo_esquina_secundario = cargar_imagen_rgba(config.ruta_logo_secundario)
        rutas_bolitas = listar_imagenes_carpeta(config.carpeta_sprites_bolitas) or config.rutas_sprites_bolitas
        self.sistema_bolitas = SistemaBolitasLogo(
            rutas_sprites=rutas_bolitas,
            gravedad_px_s2=config.gravedad_bolitas_px_s2,
            max_bolitas=config.max_bolitas,
        )

        # Configuración de MediaPipe para detectar manos (API nueva de
        # "tareas" de mediapipe >= 1.0; la vieja mp.solutions.hands ya
        # no existe en esta versión). Necesita el archivo de modelo
        # hand_landmarker.task, descargado en assets/.
        ruta_modelo = resolver_ruta_recurso(config.ruta_modelo_manos)
        opciones_base = mp_tasks.BaseOptions(model_asset_path=ruta_modelo)
        opciones_detector = mp_vision.HandLandmarkerOptions(
            base_options=opciones_base,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.8,
            min_tracking_confidence=0.8,
        )
        self.detector = mp_vision.HandLandmarker.create_from_options(opciones_detector)

    @property
    def nombre_filtro_actual(self) -> str:
        return self.claves_filtros[self.indice_filtro_activo]

    @property
    def nombre_filtro_secundario(self) -> str:
        return self.claves_filtros[(self.indice_filtro_activo + 1) % len(self.claves_filtros)]

    def ciclar_filtro(self, paso: int = 1) -> None:
        self.indice_filtro_activo = (self.indice_filtro_activo + paso) % len(self.claves_filtros)

    def renderizar_portal(self, frame: np.ndarray, pts: List[Tuple[int, int]], clave_filtro: str) -> np.ndarray:
        """Recorta la zona del portal, le aplica el filtro elegido, y la
        vuelve a pegar en el frame usando una máscara con la forma exacta
        del polígono (para que el filtro no se vea como un simple rectángulo)."""
        poligono = np.array(pts, dtype=np.int32)
        x, y, w, h = cv2.boundingRect(poligono)
        x, y = max(0, x), max(0, y)
        w, h = min(w, frame.shape[1] - x), min(h, frame.shape[0] - y)

        if w <= 10 or h <= 10:
            return frame

        roi = frame[y : y + h, x : x + w].copy()
        roi_procesada = self.filtros[clave_filtro](roi)

        mascara = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mascara, [poligono - [x, y]], 255)
        mascara_3c = cv2.merge([mascara, mascara, mascara])

        fondo = cv2.bitwise_and(roi, cv2.bitwise_not(mascara_3c))
        frente = cv2.bitwise_and(roi_procesada, mascara_3c)
        frame[y : y + h, x : x + w] = cv2.add(fondo, frente)

        cv2.polylines(frame, [poligono], isClosed=True, color=(255, 255, 255), thickness=1) #Este remarca con blanco los bordes

        color_particula = COLORES_FILTROS.get(clave_filtro, (255, 255, 255))
        self.sistema_particulas.generar_en_borde(poligono, color_particula, self.config.particulas_por_generacion)

        return frame

    def procesar_frame(self, frame: np.ndarray) -> np.ndarray:
        # Efecto espejo (más natural para el usuario) y tamaño fijo de trabajo.
        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (self.config.ancho_frame, self.config.alto_frame))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # MediaPipe espera RGB, OpenCV trabaja en BGR
        imagen_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ahora = time.time()
        # La API nueva de video pide timestamps en milisegundos, siempre
        # crecientes. Nos aseguramos de que nunca se repita ni retroceda.
        timestamp_ms = int(ahora * 1000)
        if timestamp_ms <= self.ultimo_timestamp_ms:
            timestamp_ms = self.ultimo_timestamp_ms + 1
        self.ultimo_timestamp_ms = timestamp_ms
        resultados = self.detector.detect_for_video(imagen_mp, timestamp_ms)

        puntas_por_mano = []
        cantidad_puños = 0
        es_moño = False

        if resultados.hand_landmarks:
            for landmarks_mano in resultados.hand_landmarks:
                # (antes acá se dibujaba el esqueleto de la mano con
                # mp_dibujo.draw_landmarks; en la API nueva se puede volver
                # a agregar dibujando manualmente si hace falta)

                lm = landmarks_mano
                # Puntas de: pulgar, índice, medio, anular, meñique (en píxeles)
                puntas = [(int(lm[i].x * self.config.ancho_frame), int(lm[i].y * self.config.alto_frame)) for i in [4, 8, 12, 16, 20]]
                puntas_por_mano.append(puntas)

                # --- Gesto: pellizco rápido pulgar-meñique -> cambia de filtro ---
                if UtilidadesGeometria.distancia_euclidiana(puntas[0], puntas[4]) < self.config.umbral_pinch_px:
                    if ahora - self.ultimo_cambio_filtro > self.config.cooldown_filtro_seg:
                        self.ciclar_filtro(1)
                        self.ultimo_cambio_filtro = ahora

                # --- Gesto: puño cerrado (se cuenta para el cambio de modo 2D/3D) ---
                if UtilidadesGeometria.es_puño_cerrado(lm, self.config.ancho_frame, self.config.alto_frame, self.config.umbral_distancia_puño_px):
                    cantidad_puños += 1

                # --- Gesto: seña "OK" 👌 -> llueven bolitas del logo desde arriba ---
                if UtilidadesGeometria.es_señal_ok(lm, self.config.ancho_frame, self.config.alto_frame, self.config.umbral_pinch_ok_px):
                    if ahora - self.ultimo_spawn_ok > self.config.cooldown_gesto_ok_seg:
                        self.sistema_bolitas.generar_desde_arriba(
                            self.config.bolitas_por_generacion,
                            self.config.ancho_frame,
                            self.config.margen_superior_spawn_px,
                            self.config.tamaño_min_bolita_px,
                            self.config.tamaño_max_bolita_px,
                        )
                        self.ultimo_spawn_ok = ahora

            # --- Gesto: dos puños a la vez -> alterna modo 2D/3D ---
            #if cantidad_puños == 2 and (ahora - self.ultimo_cambio_modo > self.config.cooldown_modo_seg):
            #    self.modo_3d = not self.modo_3d
            #    self.ultimo_cambio_modo = ahora

            if self.modo_3d:
                if len(puntas_por_mano) == 2:
                    t1, t2 = puntas_por_mano[0], puntas_por_mano[1]
                    frame = self.renderizar_portal(frame, [t1[0], t1[1], t1[2], t2[2], t2[1], t2[0]], self.nombre_filtro_actual)
                    frame = self.renderizar_portal(frame, [t1[2], t1[3], t1[4], t2[4], t2[3], t2[2]], self.nombre_filtro_secundario)
                elif len(puntas_por_mano) == 1:
                    frame = self.renderizar_portal(frame, puntas_por_mano[0], self.nombre_filtro_actual)
            else:
                if len(puntas_por_mano) == 2:
                    esquinas = [puntas_por_mano[0][0], puntas_por_mano[0][1], puntas_por_mano[1][0], puntas_por_mano[1][1]]
                    if UtilidadesGeometria.esta_mano_rotada(esquinas[0], esquinas[1]) or UtilidadesGeometria.esta_mano_rotada(esquinas[2], esquinas[3]):
                        cuadrilatero = UtilidadesGeometria.ordenar_cuadrilatero_moño(esquinas)
                        es_moño = True
                    else:
                        cuadrilatero = UtilidadesGeometria.ordenar_cuadrilatero_limpio(esquinas)
                    frame = self.renderizar_portal(frame, cuadrilatero, self.nombre_filtro_actual)
                elif len(puntas_por_mano) == 1:
                    t = puntas_por_mano[0]
                    frame = self.renderizar_portal(frame, [t[0], t[1], t[2], t[4]], self.nombre_filtro_actual)

        # Actualizamos y dibujamos los efectos de partículas/bolitas SIEMPRE,
        # aunque no haya manos en cuadro, para que las que ya existen sigan
        # su animación (caer, apagarse) en vez de quedar congeladas.
        dt = ahora - self.ultimo_tiempo_frame
        self.ultimo_tiempo_frame = ahora

        self.sistema_particulas.actualizar(dt)
        self.sistema_particulas.dibujar(frame)

        self.sistema_bolitas.actualizar(dt, self.config.alto_frame)
        self.sistema_bolitas.dibujar(frame)

        self._dibujar_hud(frame, es_moño)
        superponer_logo(frame, self.carrusel_logos.imagen_actual(ahora), self.config.ancho_logo, self.config.margen_logo_px, esquina="abajo-izquierda")
        superponer_logo(frame, self.logo_esquina_secundario, self.config.ancho_logo_secundario, self.config.margen_logo_secundario_px, esquina="abajo-derecha")
        return frame

    def _dibujar_hud(self, frame: np.ndarray, es_moño: bool) -> None:
        """HUD = texto informativo superpuesto (controles)."""
       #cv2.putText(frame, "'F' pantalla completa / 'R' pantalla de inicio / 'Q' para salir", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 2)


NOMBRE_VENTANA = "Bienvenidos a ChalinTech"


def ajustar_frame_a_ventana(frame: np.ndarray, nombre_ventana: str) -> np.ndarray:
    """Escala el frame al tamaño actual de la ventana, manteniendo la
    relación de aspecto (agrega barras negras si hace falta) para que
    no se vea deformado al agrandar/achicar la ventana con el mouse."""
    try:
        _, _, ancho_ventana, alto_ventana = cv2.getWindowImageRect(nombre_ventana)
    except cv2.error:
        return frame

    if ancho_ventana <= 0 or alto_ventana <= 0:
        return frame

    alto_frame, ancho_frame = frame.shape[:2]
    escala = min(ancho_ventana / ancho_frame, alto_ventana / alto_frame)
    nuevo_ancho, nuevo_alto = max(1, int(ancho_frame * escala)), max(1, int(alto_frame * escala))
    redimensionado = cv2.resize(frame, (nuevo_ancho, nuevo_alto), interpolation=cv2.INTER_LINEAR)

    lienzo = np.zeros((alto_ventana, ancho_ventana, 3), dtype=np.uint8)
    desplaz_x, desplaz_y = (ancho_ventana - nuevo_ancho) // 2, (alto_ventana - nuevo_alto) // 2
    lienzo[desplaz_y : desplaz_y + nuevo_alto, desplaz_x : desplaz_x + nuevo_ancho] = redimensionado
    return lienzo


def mostrar_pantalla_inicio(nombre_ventana: str, ancho: int, alto: int) -> bool:
    """Muestra una pantalla de bienvenida con instrucciones antes de
    arrancar la cámara. Se queda esperando hasta que el usuario apriete
    una tecla. Devuelve False si cerró la ventana o apretó 'Q' (para
    salir sin llegar a abrir la cámara), True en cualquier otro caso."""
    lienzo = np.zeros((alto, ancho, 3), dtype=np.uint8)

    titulo = "CHALINTECH"
    cv2.putText(lienzo, titulo, (ancho // 2 - 150, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3)

    instrucciones = [
        "Junta o separa las manos para armar el portal",
        "Pellizca (pulgar + menique) para cambiar de filtro",
        "Hace la senia de 'OK' para que llueva el logo",
        "",
        "Presiona cualquier tecla para comenzar...",
    ]
    y = 220
    for linea in instrucciones:
        color = (0, 255, 255) if linea.startswith("Presiona") else (200, 200, 200)
        cv2.putText(lienzo, linea, (ancho // 2 - 260, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        y += 40

    cv2.imshow(nombre_ventana, lienzo)

    while True:
        tecla = cv2.waitKey(50) & 0xFF
        if cv2.getWindowProperty(nombre_ventana, cv2.WND_PROP_VISIBLE) < 1:
            return False  # cerró la ventana con la X
        if tecla == ord("q"):
            return False  # quiere salir directamente
        if tecla != 255:  # 255 = ninguna tecla apretada en este ciclo
            return True


def principal() -> None:
    config = ConfiguracionPipeline()
    procesador = ProcesadorPortal(config)
    captura = cv2.VideoCapture(config.indice_camara)

    if not captura.isOpened():
        print("[ERROR] No se detectó la cámara.")
        return

    # WINDOW_NORMAL habilita agrandar/achicar, mover y estirar la ventana
    # a gusto (vertical, horizontal, como sea); con la tecla 'F' además se
    # puede pasar a pantalla completa. ajustar_frame_a_ventana() se encarga
    # de que la imagen se vea bien en cualquier tamaño/proporción, agregando
    # franjas negras en vez de deformar la imagen.
    cv2.namedWindow(NOMBRE_VENTANA, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(NOMBRE_VENTANA, config.ancho_frame, config.alto_frame)

    if not mostrar_pantalla_inicio(NOMBRE_VENTANA, config.ancho_frame, config.alto_frame):
        captura.release()
        cv2.destroyAllWindows()
        return

    pantalla_completa = False

    while True:
        capturo_bien, frame = captura.read()
        if not capturo_bien:
            print("[ERROR] No se pudo leer un frame de la cámara.")
            break

        frame_procesado = procesador.procesar_frame(frame)
        frame_para_mostrar = ajustar_frame_a_ventana(frame_procesado, NOMBRE_VENTANA)
        cv2.imshow(NOMBRE_VENTANA, frame_para_mostrar)

        # Si el usuario cierra la ventana con la X, cortamos el loop en
        # vez de seguir intentando dibujar sobre una ventana que ya no existe.
        if cv2.getWindowProperty(NOMBRE_VENTANA, cv2.WND_PROP_VISIBLE) < 1:
            break

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q"):
            break
        #elif tecla == ord("c"):
        #    procesador.modo_3d = not procesador.modo_3d
        elif tecla == ord("n"):
            procesador.ciclar_filtro(1)
        elif tecla == ord("p"):
            procesador.ciclar_filtro(-1)
        elif tecla == ord("b"):
            procesador.sistema_bolitas.siguiente_sprite()
        elif tecla == ord("s"):
            cv2.imwrite(f"cap_{int(time.time())}.png", frame_procesado)
        elif tecla == ord("f"):
            # Alterna entre ventana normal (se puede mover/estirar) y
            # pantalla completa, adaptándose al monitor que sea.
            pantalla_completa = not pantalla_completa
            cv2.setWindowProperty(
                NOMBRE_VENTANA,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if pantalla_completa else cv2.WINDOW_NORMAL,
            )
        elif tecla == ord("r"):
            # Vuelve a mostrar la pantalla de inicio con las instrucciones,
            # sin cerrar el programa. Si ahí el usuario cierra la ventana
            # o aprieta 'Q', recién ahí cortamos todo.
            if not mostrar_pantalla_inicio(NOMBRE_VENTANA, config.ancho_frame, config.alto_frame):
                break

    captura.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    principal()