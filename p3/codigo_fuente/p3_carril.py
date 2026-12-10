#!/usr/bin/env python3
"""
Práctica 3 — Detección y redescripción del carril con OpenCV (sin ROS).

--------------------------------------------------------------------
POR QUÉ VISIÓN TRADICIONAL Y NO UNA CNN
--------------------------------------------------------------------
Las marcas del carril de la RoboboCity son líneas de color uniforme sobre
asfalto oscuro: un umbral de color las separa bien, y cada parámetro
(región de interés, rangos HSV, ancho esperado) tiene un significado
físico que se puede medir y reajustar en el aula sin reentrenar nada. Eso
es justo lo que pide la transferencia: si en el real cambia la luz, se
corrigen los umbrales del perfil y la observación sigue significando lo
mismo. Una CNN necesitaría imágenes etiquetadas de los dos mundos.

--------------------------------------------------------------------
ALGORITMO
--------------------------------------------------------------------
  1. Se recorta la ROI (parte baja de la imagen, delante del robot).
  2. Máscara de líneas a resolución completa: unión de los rangos HSV del
     perfil, sin la caja del guía detectado (su carrocería es clara y se
     confundiría con una línea). Después se reduce la máscara a la escala
     'ancho_proceso_px' (y, si se pide, apertura morfológica). Umbralizar
     antes de reducir conserva las líneas finas y lejanas.
  3. En 'n_filas' filas de la ROI, de abajo arriba, se buscan los tramos de
     máscara (posibles líneas) y se toma la línea más cercana a cada lado de
     un punto de referencia (el centro estimado en la fila anterior; en la
     fila de abajo, el del fotograma anterior). Con las dos líneas, y si su
     separación se parece al ancho de carril esperado en esa fila
     (perspectiva lineal, 'ancho_carril_frac'), el centro es el punto medio
     (peso 1). Con una sola, el centro está a medio ancho esperado de ella
     (peso 0,5).
  4. Cada centro se expresa en ANCHOS DE CARRIL respecto al eje del robot,
     dividiendo por el ancho esperado en su fila: eso deshace en gran parte
     la perspectiva, así que X es aproximadamente proporcional a metros.
     Con la profundidad v (0 abajo, 1 arriba de la ROI) se ajusta por
     mínimos cuadrados ponderados X(v) = c0 + c1·v + c2·v².

--------------------------------------------------------------------
REDESCRIPCIÓN (lo que recibe la política, en [-1, 1] salvo validez)
--------------------------------------------------------------------
  valido          [0, 1] fracción ponderada de filas con centro, por la
                  calidad del ajuste (residuo). 0 si hay menos de
                  min_filas_validas filas o la imagen es vieja.
  desplazamiento  2·c0: posición del centro del carril respecto al robot en
                  semianchos de carril (> 0: el centro está a la derecha,
                  hay que ir a la derecha). ±1 = robot sobre una línea.
  angulo          atan2(X(v_a), v_a) / escala_angulo_rad: ángulo hacia el
                  punto del centro del carril a la profundidad
                  fila_adelantada (combina desplazamiento y orientación).
  curvatura       c2 / escala_curvatura: > 0 el carril curva a la derecha.

Uso fuera de línea, para ajustar umbrales sobre capturas
(p3_herramientas.py --capturar), sin ROS:
    python3 p3_carril.py --carpeta capturas/sim_xxx --perfil perfil_sim.json
    python3 p3_carril.py --carpeta capturas/real_xxx --perfil perfil_real.json --calibrar-ancho --guardar
Escribe en <carpeta>/carril/ cada imagen con la máscara y el ajuste dibujados.
"""

import argparse
import csv
import glob
import math
import os

import numpy as np

try:
    import cv2
except ImportError:          # p3_carril se importa también para leer constantes
    cv2 = None

NOMBRES_SALIDA = ('valido', 'desplazamiento', 'angulo', 'curvatura')


def _tramos(fila, ancho_min, ancho_max):
    """Centros (px) de los tramos de True de una fila con ancho admitido."""
    f = np.r_[False, fila.astype(bool), False]
    cambios = np.flatnonzero(f[1:] != f[:-1])
    ini, fin = cambios[0::2], cambios[1::2]
    anchos = fin - ini
    ok = (anchos >= ancho_min) & (anchos <= ancho_max)
    return 0.5 * (ini[ok] + fin[ok] - 1)


class DetectorCarril:

    def __init__(self, perfil):
        self.c = perfil['carril']
        self.ancho_proc = int(perfil['camara']['ancho_proceso_px'])
        self.reiniciar()

    def reiniciar(self):
        self._ref_abajo = None           # centro (px de la ROI) en la fila de abajo del fotograma anterior
        self._ultimo = {'valido': 0.0, 'desplazamiento': 0.0, 'angulo': 0.0, 'curvatura': 0.0}

    # -----------------------------------------------------------------

    def _roi_completa(self, h, w):
        """(y0, y1, x0, x1) de la ROI en píxeles de la imagen original."""
        r = self.c['roi']
        y0, x0 = int(r['y_ini_frac'] * h), int(r['x_ini_frac'] * w)
        y1 = min(max(int(r['y_fin_frac'] * h), y0 + 2), h)
        x1 = min(max(int(r['x_fin_frac'] * w), x0 + 2), w)
        return y0, y1, x0, x1

    def mascara_roi(self, bgr, caja_guia=None):
        """Máscara de líneas de la ROI, ya reducida a la escala de proceso.

        El umbral de color se aplica a resolución COMPLETA y después se
        reduce la máscara (un píxel reducido es línea si lo es al menos un
        ~15 % de los originales que cubre): reducir antes la imagen mezcla
        las líneas finas y lejanas con el asfalto y desaparecen.
        caja_guia: (cx, cy, ancho, alto) en fracción de la imagen, o None.
        Devuelve (máscara uint8 0/255, roi en px originales, escala).
        """
        h, w = bgr.shape[:2]
        y0, y1, x0, x1 = self._roi_completa(h, w)
        hsv = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        m = np.zeros(hsv.shape[:2], np.uint8)
        for u in self.c['umbrales_hsv']:
            (h0, h1), (s0, s1), (v0, v1) = u['h'], u['s'], u['v']
            if h0 <= h1:
                m |= cv2.inRange(hsv, (h0, s0, v0), (h1, s1, v1))
            else:                                       # rango que da la vuelta (rojos)
                m |= cv2.inRange(hsv, (h0, s0, v0), (180, s1, v1))
                m |= cv2.inRange(hsv, (0, s0, v0), (h1, s1, v1))
        if caja_guia is not None and self.c.get('excluir_caja_guia', True):
            # El detector enmarca la carrocería; el móvil y su soporte (claros)
            # quedan ENCIMA de la caja: se borra también hacia arriba.
            mg = self.c.get('margen_caja_guia', {})
            ml, mar, mab = mg.get('lados', 0.6), mg.get('arriba', 0.6), mg.get('abajo', 0.6)
            cx, cy, bw, bh = caja_guia
            xa, xb = int((cx - ml * bw) * w) - x0, int(math.ceil((cx + ml * bw) * w)) - x0
            ya, yb = int((cy - mar * bh) * h) - y0, int(math.ceil((cy + mab * bh) * h)) - y0
            m[max(ya, 0):max(yb, 0), max(xa, 0):max(xb, 0)] = 0
        escala = self.ancho_proc / float(w)
        tam = (max(int(round((x1 - x0) * escala)), 2), max(int(round((y1 - y0) * escala)), 2))
        m = np.where(cv2.resize(m, tam, interpolation=cv2.INTER_AREA) > 40, 255, 0).astype(np.uint8)
        r = int(self.c.get('apertura_px', 0))
        if r > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        return m, (y0, y1, x0, x1), escala

    def _ancho_esperado(self, u, ancho_roi):
        """Ancho esperado (px) en la fila de profundidad u (0 abajo, 1 arriba)."""
        a = self.c['ancho_carril_frac']
        return ancho_roi * (a['abajo'] + (a['arriba'] - a['abajo']) * u)

    def _filas(self, m_roi):
        """Índices de fila de la ROI (de abajo arriba) y su profundidad u."""
        alto = m_roi.shape[0]
        n = int(self.c['n_filas'])
        idx = np.linspace(alto - 2, 1, n).round().astype(int)
        return [(int(i), (alto - 2 - i) / max(alto - 3, 1)) for i in idx]

    # -----------------------------------------------------------------

    def detectar(self, bgr, caja_guia=None, depurar=False):
        """Redescripción del carril de una imagen BGR (cualquier resolución).

        Devuelve un diccionario con NOMBRES_SALIDA, 'filas' (puntos usados)
        y, si depurar, la imagen reducida y la máscara.
        """
        m_roi, roi, escala = self.mascara_roi(bgr, caja_guia)
        y0, x0 = 0, 0                         # coordenadas de la máscara reducida
        ancho_roi = m_roi.shape[1]
        x_robot = (self.c['centro_robot_frac'] * bgr.shape[1] - roi[2]) * escala
        amin, amax = self.c['ancho_linea_px']
        tol = self.c['tolerancia_ancho']

        ref = self._ref_abajo if self._ref_abajo is not None else x_robot
        puntos = []                           # (u, X en anchos de carril, peso, x_px, y_px)
        for i, u in self._filas(m_roi):
            banda = m_roi[max(i - 1, 0):i + 2].max(axis=0) > 0
            centros = _tramos(banda, amin, amax)
            esperado = self._ancho_esperado(u, ancho_roi)
            izq = centros[centros < ref]
            der = centros[centros >= ref]
            l = izq.max() if len(izq) else None
            r = der.min() if len(der) else None
            centro, peso = None, 0.0
            if l is not None and r is not None and abs((r - l) - esperado) <= tol * esperado:
                centro, peso = 0.5 * (l + r), 1.0
            else:
                # Una sola línea útil: la que queda a una distancia de la
                # referencia más parecida a medio ancho de carril.
                cand = []
                if l is not None:
                    cand.append((abs((ref - l) - esperado / 2), l + esperado / 2))
                if r is not None:
                    cand.append((abs((r - ref) - esperado / 2), r - esperado / 2))
                if cand:
                    err, c = min(cand)
                    if err <= 0.5 * esperado:
                        centro, peso = c, 0.5
            if centro is not None:
                X = (centro - x_robot) / esperado
                puntos.append((u, X, peso, centro + x0, i + y0))
                ref = centro

        res = dict(self._ultimo)
        res['valido'] = 0.0
        res['filas'] = puntos
        if len(puntos) >= int(self.c['min_filas_validas']):
            u = np.array([p[0] for p in puntos])
            X = np.array([p[1] for p in puntos])
            w = np.array([p[2] for p in puntos])
            grado = 2 if len(puntos) >= 2 * int(self.c['min_filas_validas']) else 1
            coef = np.polynomial.polynomial.polyfit(u, X, grado, w=np.sqrt(w))
            c = np.r_[coef, np.zeros(3 - len(coef))]
            pred = c[0] + c[1] * u + c[2] * u ** 2
            rmse = float(np.sqrt(np.sum(w * (pred - X) ** 2) / np.sum(w)))
            cobertura = float(np.sum(w)) / int(self.c['n_filas'])
            valido = min(cobertura, 1.0) * max(0.0, 1.0 - rmse / 0.25)
            ua = 1.0 - float(self.c['fila_adelantada_frac'])
            Xa = c[0] + c[1] * ua + c[2] * ua ** 2
            nuevo = {
                'valido': valido,
                'desplazamiento': float(np.clip(2.0 * c[0], -1.0, 1.0)),
                'angulo': float(np.clip(math.atan2(Xa, ua) / self.c['escala_angulo_rad'], -1.0, 1.0)),
                'curvatura': float(np.clip(c[2] / self.c['escala_curvatura'], -1.0, 1.0)),
            }
            a = float(self.c.get('suavizado', 0.0))
            if a > 0 and self._ultimo['valido'] > 0:
                for k in ('desplazamiento', 'angulo', 'curvatura'):
                    nuevo[k] = a * self._ultimo[k] + (1 - a) * nuevo[k]
            res.update(nuevo)
            res['coef'] = c.tolist()
            res['rmse'] = rmse
            self._ultimo = {k: res[k] for k in NOMBRES_SALIDA}
            self._ref_abajo = puntos[0][3] - x0
        else:
            self._ref_abajo = None
        if depurar:
            res['img'] = bgr
            res['mascara'] = m_roi
            res['roi'] = roi
            res['escala'] = escala
        return res

    # -----------------------------------------------------------------
    # Calibración y depuración
    # -----------------------------------------------------------------

    def medir_anchos(self, bgr, caja_guia=None):
        """(u, ancho en fracción de la ROI) de las filas con dos líneas a
        ambos lados del eje del robot, sin exigir el ancho esperado. Con el
        robot centrado en el carril sirve para calibrar ancho_carril_frac."""
        m_roi, roi, escala = self.mascara_roi(bgr, caja_guia)
        x_robot = (self.c['centro_robot_frac'] * bgr.shape[1] - roi[2]) * escala
        amin, amax = self.c['ancho_linea_px']
        salida = []
        for i, u in self._filas(m_roi):
            centros = _tramos(m_roi[max(i - 1, 0):i + 2].max(axis=0) > 0, amin, amax)
            izq, der = centros[centros < x_robot], centros[centros >= x_robot]
            if len(izq) and len(der):
                salida.append((u, (der.min() - izq.max()) / float(m_roi.shape[1])))
        return salida

    def dibujar(self, res, ancho=480):
        """Imagen de depuración: la imagen con la máscara de la ROI en rojo, la
        ROI, el eje del robot y los centros por fila (verde: dos líneas;
        amarillo: una). Necesita detectar(depurar=True)."""
        bgr, (y0, y1, x0, x1), esc = res['img'], res['roi'], res['escala']
        f = ancho / float(bgr.shape[1])
        img = cv2.resize(bgr, (ancho, int(round(bgr.shape[0] * f))), interpolation=cv2.INTER_AREA)
        Y0, Y1, X0, X1 = [int(round(v * f)) for v in (y0, y1, x0, x1)]
        m = cv2.resize(res['mascara'], (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_NEAREST)
        img[Y0:Y1, X0:X1][m > 0] = (0, 0, 255)
        cv2.rectangle(img, (X0, Y0), (X1 - 1, Y1 - 1), (255, 255, 0), 1)
        xr = int(self.c['centro_robot_frac'] * ancho)
        cv2.line(img, (xr, Y0), (xr, Y1 - 1), (255, 0, 255), 1)
        k = f / esc                                   # px de la máscara -> px del dibujo
        for (_, _, peso, xp, yp) in res['filas']:
            col = (0, 255, 0) if peso >= 1 else (0, 255, 255)
            cv2.drawMarker(img, (int(round(X0 + xp * k)), int(round(Y0 + yp * k))), col,
                           cv2.MARKER_CROSS, 7, 2)
        texto = 'val {:.2f} desp {:+.2f} ang {:+.2f} curv {:+.2f}'.format(
            res['valido'], res['desplazamiento'], res['angulo'], res['curvatura'])
        cv2.putText(img, texto, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        return img


# =====================================================================
# Uso fuera de línea
# =====================================================================

def _leer_cajas(carpeta):
    """Caja del guía de cada captura (deteccion.csv de --capturar), si hay."""
    ruta = os.path.join(carpeta, 'capturas.csv')
    cajas = {}
    if os.path.exists(ruta):
        with open(ruta, newline='') as f:
            for fila in csv.DictReader(f):
                if fila.get('guia_visible') in ('1', 'True') and fila.get('caja_cx'):
                    cx, cy, bw, bh = (float(fila[k]) for k in ('caja_cx', 'caja_cy', 'caja_w', 'caja_h'))
                    if cy >= 0.995:              # caja fantasma del robot real (ver p3_guia)
                        continue
                    # Capturas anteriores a la corrección de p3_guia: alto en fracción del
                    # alto y ancho en fracción del ancho (imagen 480x640 -> factor 0,75).
                    if bh < 0.5 * bw * 0.75:
                        bh = bw * 0.75
                    cajas[fila['imagen']] = (cx, cy, bw, bh)
    return cajas


def main():
    import p3_comun
    ap = argparse.ArgumentParser(description='Detector de carril sobre imágenes guardadas.')
    ap.add_argument('--carpeta', required=True, help='carpeta con .png/.jpg (de --capturar)')
    ap.add_argument('--perfil', default='perfil_sim.json')
    ap.add_argument('--calibrar-ancho', action='store_true',
                    help='ajusta ancho_carril_frac con imágenes con el robot centrado en el carril')
    ap.add_argument('--guardar', action='store_true', help='escribe la calibración en el perfil')
    ap.add_argument('--sin-imagenes', action='store_true', help='no escribe las imágenes de depuración')
    a = ap.parse_args()

    perfil = p3_comun.cargar_perfil(a.perfil)
    det = DetectorCarril(perfil)
    rutas = sorted(glob.glob(os.path.join(a.carpeta, '*.png')) + glob.glob(os.path.join(a.carpeta, '*.jpg')))
    if not rutas:
        raise SystemExit('No hay imágenes en ' + a.carpeta)
    cajas = _leer_cajas(a.carpeta)
    salida = os.path.join(a.carpeta, 'carril')
    os.makedirs(salida, exist_ok=True)
    filas, anchos = [], []
    for ruta in rutas:
        img = cv2.imread(ruta)
        nombre = os.path.basename(ruta)
        caja = cajas.get(nombre)
        if a.calibrar_ancho:
            anchos += det.medir_anchos(img, caja)
        det.reiniciar()                  # cada imagen por separado (no es una secuencia)
        res = det.detectar(img, caja, depurar=True)
        filas.append([nombre] + [round(res[k], 4) for k in NOMBRES_SALIDA] + [len(res['filas'])])
        if not a.sin_imagenes:
            cv2.imwrite(os.path.join(salida, nombre.rsplit('.', 1)[0] + '_carril.png'), det.dibujar(res))
    with open(os.path.join(salida, 'carril.csv'), 'w', newline='') as f:
        csv.writer(f).writerows([['imagen'] + list(NOMBRES_SALIDA) + ['n_filas']] + filas)
    val = np.array([f[1] for f in filas])
    print('{} imágenes. Validez media {:.2f}; válidas (> 0,5): {:.0f} %.  Resultados en {}'.format(
        len(filas), val.mean(), 100 * np.mean(val > 0.5), salida))

    if a.calibrar_ancho:
        if len(anchos) < 10:
            raise SystemExit('Muy pocas filas con dos líneas ({}): revisa los umbrales.'.format(len(anchos)))
        u, w = np.array(anchos).T
        # Ajuste robusto: recta y descarte de los residuos grandes (otra línea, etc.)
        for _ in range(3):
            b, m_ = np.polynomial.polynomial.polyfit(u, w, 1)
            r = np.abs(w - (b + m_ * u))
            ok = r <= max(2.5 * np.median(r), 0.02)
            u, w = u[ok], w[ok]
        abajo, arriba = float(b), float(b + m_)
        print('ancho_carril_frac: abajo {:.3f}  arriba {:.3f}  ({} filas)'.format(abajo, arriba, len(u)))
        if a.guardar:
            perfil['carril']['ancho_carril_frac'] = {'abajo': round(abajo, 3), 'arriba': round(arriba, 3)}
            p3_comun.guardar_perfil(perfil)
            print('Guardado en ' + a.perfil)


if __name__ == '__main__':
    main()
