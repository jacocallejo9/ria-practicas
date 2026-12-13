#!/usr/bin/env python3
"""
Práctica 3 — Utilidades comunes, sin ROS 2 (se pueden importar y probar en
Windows).

  - Perfiles de configuración (perfil_sim.json / perfil_real.json): lectura,
    escritura y comprobación de que un modelo entrenado con un perfil se
    puede ejecutar con otro (misma observación y misma acción).
  - Geometría del simulador (verdad del terreno): ángulos, rumbos y la línea
    central del carril, y los ajustes de calibración (ajustar_distancia,
    ajustar_fov). Vienen de p1_comun.py de la P1: se copian aquí, como hizo
    la P2, para que la entrega de la P3 funcione sola.
  - Pequeñas funciones numéricas compartidas.

Convenciones del simulador: mm y grados, suelo en el plano (x, z),
orientación en la componente y de la rotación. Aquí todo se pasa a metros y
radianes. Los ángulos en el plano se miden como atan2(dx, dz).
"""

import copy
import json
import math

import numpy as np


# =====================================================================
# Perfiles
# =====================================================================

def cargar_perfil(ruta):
    with open(ruta, encoding='utf-8') as f:
        perfil = json.load(f)
    perfil['_ruta'] = ruta
    return perfil


def guardar_perfil(perfil, ruta=None):
    ruta = ruta or perfil.get('_ruta')
    datos = {k: v for k, v in perfil.items() if k != '_ruta'}
    with open(ruta, 'w', encoding='utf-8') as f:
        json.dump(datos, f, indent=2, ensure_ascii=False)
        f.write('\n')


def es_simulacion(perfil):
    return perfil.get('entorno') == 'sim' and 'simulador' in perfil


def sin_comentarios(d):
    """Copia de un diccionario sin las claves de comentario ('_...')."""
    if isinstance(d, dict):
        return {k: sin_comentarios(v) for k, v in d.items() if not k.startswith('_')}
    if isinstance(d, list):
        return [sin_comentarios(v) for v in d]
    return d


def contrato_politica(perfil):
    """Lo que define la observación y la acción que entiende la red.

    Dos perfiles son compatibles para un mismo modelo si su contrato es
    igual. Los factores de motor (factor_v, factor_w) NO entran: son
    precisamente la calibración que cambia de un mundo a otro.
    """
    pol = sin_comentarios(copy.deepcopy(perfil['politica']))
    acc = pol['accion']
    acc.pop('factor_v', None)
    acc.pop('factor_w', None)
    c = perfil['carril']
    carril = {k: c[k] for k in ('escala_angulo_rad', 'escala_curvatura', 'fila_adelantada_frac')}
    return {'accion': acc, 'normalizacion': pol['normalizacion'], 'carril': carril}


def diferencias_contrato(a, b, prefijo=''):
    """Lista de claves en las que difieren dos contratos."""
    dif = []
    claves = set(a) | set(b) if isinstance(a, dict) and isinstance(b, dict) else None
    if claves is None:
        return [] if a == b else [prefijo.rstrip('.')]
    for k in sorted(claves):
        if k not in a or k not in b:
            dif.append(prefijo + k)
        elif isinstance(a[k], dict) and isinstance(b[k], dict):
            dif += diferencias_contrato(a[k], b[k], prefijo + k + '.')
        elif a[k] != b[k]:
            dif.append(prefijo + k)
    return dif


# =====================================================================
# Funciones numéricas
# =====================================================================

def rampa(v, cero, uno):
    """0 en 'cero', 1 en 'uno', lineal entre ambos y saturada fuera."""
    return min(max((v - cero) / (uno - cero), 0.0), 1.0) + 0.0


def recortar(v, lo=-1.0, hi=1.0):
    return float(min(max(v, lo), hi))


def proximidad_ir(valor, saturacion):
    """Lectura cruda del IR -> proximidad en [0, 1], en escala logarítmica."""
    return min(math.log1p(max(valor, 0)) / math.log1p(saturacion), 1.0)


def envolver(a):
    """Ángulo en (-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def vector_rumbo(rumbo):
    return np.array([math.sin(rumbo), math.cos(rumbo)])


def angulo_hacia(origen, destino):
    d = np.asarray(destino, dtype=float) - np.asarray(origen, dtype=float)
    return math.atan2(d[0], d[1])


class ConvencionRumbo:
    """rumbo = signo · rotation.y + offset (ver p1_comun.py de la P1)."""

    def __init__(self, signo=1, offset_deg=0.0):
        self.signo = 1 if signo >= 0 else -1
        self.offset = math.radians(offset_deg)

    def __call__(self, yaw_deg):
        return envolver(self.signo * math.radians(yaw_deg) + self.offset)

    def a_yaw(self, rumbo):
        """Inversa: rumbo (rad) -> rotation.y (grados)."""
        return math.degrees(envolver(rumbo - self.offset)) * self.signo

    @staticmethod
    def estimar(yaws_deg, rumbos_mov):
        """Elige signo y desfase a partir de pares (rotación, rumbo de avance).

        Devuelve (signo, offset_deg, R); R ≈ 1 si la convención es
        consistente.
        """
        yaw = np.radians(np.asarray(yaws_deg, dtype=float))
        mov = np.asarray(rumbos_mov, dtype=float)
        mejor = None
        for signo in (1, -1):
            dif = mov - signo * yaw
            c, s = np.mean(np.cos(dif)), np.mean(np.sin(dif))
            R = math.hypot(c, s)
            if mejor is None or R > mejor[2] + 1e-6:
                mejor = (signo, math.degrees(math.atan2(s, c)), R)
        return mejor


# ajustar_distancia y ajustar_fov: copiadas sin cambios de p1_comun.py (P1).
# En la P3 'sizes' es el tamaño aparente de la caja del guía (fracción de la
# imagen) en vez del área del blob de la pelota; el modelo d = k·size^(-p)
# es el mismo (con alto o ancho, estenopeica pura: p = 1).

def ajustar_distancia(sizes, distancias):
    """Ajuste de d = k·size^(-p): recta en escala logarítmica.

    log d = log k - p·log size, por mínimos cuadrados; así el error que se
    minimiza es relativo, que es lo que importa (1 cm a 0,2 m pesa lo
    mismo que 4,5 cm a 0,9 m). Devuelve (k, p, rmse en metros).
    """
    s = np.asarray(sizes, dtype=float)
    d = np.asarray(distancias, dtype=float)
    A = np.c_[np.ones_like(s), -np.log(s)]
    (log_k, p), *_ = np.linalg.lstsq(A, np.log(d), rcond=None)
    k = math.exp(log_k)
    rmse = float(np.sqrt(np.mean((k * s ** -p - d) ** 2)))
    return float(k), float(p), rmse


def ajustar_fov(x_norm, angulos):
    """Mínimos cuadrados de tan(θ) = T · x_norm. Devuelve (fov_deg, signo, rmse_deg).

    El signo dice si una x positiva corresponde a un ángulo positivo o
    negativo en la convención de rumbos; el campo de visión es 2·atan(|T|).
    """
    x = np.asarray(x_norm, dtype=float)
    t = np.tan(np.asarray(angulos, dtype=float))
    T = float(np.sum(x * t) / np.sum(x * x))
    pred = np.arctan(T * x)
    rmse = float(np.degrees(np.sqrt(np.mean((pred - np.arctan(t)) ** 2))))
    return math.degrees(2.0 * math.atan(abs(T))), (1 if T >= 0 else -1), rmse


# =====================================================================
# Línea central del carril (sólo verdad del terreno, simulación)
# =====================================================================

class LineaCentral:
    """Polilínea cerrada que recorre el guía, en metros.

    Da la abscisa curvilínea s de un punto (su posición en la vuelta), el
    error lateral e (distancia con signo a la línea: + hacia el interior
    del anillo), la separación a lo largo de la línea y la curvatura.
    """

    def __init__(self, puntos):
        self.p = np.asarray(puntos, dtype=float)
        seg = np.roll(self.p, -1, axis=0) - self.p
        self.long_seg = np.linalg.norm(seg, axis=1)
        self.tang = seg / np.maximum(self.long_seg[:, None], 1e-9)
        self.s = np.r_[0.0, np.cumsum(self.long_seg)[:-1]]
        self.L = float(self.long_seg.sum())
        x, z = self.p[:, 0], self.p[:, 1]
        area = 0.5 * np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z)
        self.signo_interior = 1.0 if area > 0 else -1.0

    def proyectar(self, q):
        """(s, e): abscisa en m y error lateral con signo en m."""
        q = np.asarray(q, dtype=float)
        t = np.clip(np.sum((q - self.p) * self.tang, axis=1), 0.0, self.long_seg)
        pie = self.p + self.tang * t[:, None]
        dist = np.linalg.norm(q - pie, axis=1)
        i = int(np.argmin(dist))
        v = q - pie[i]
        izquierda = self.tang[i, 0] * v[1] - self.tang[i, 1] * v[0]
        e = math.copysign(dist[i], izquierda) * self.signo_interior
        return float(self.s[i] + t[i]), float(e)

    def punto(self, s):
        """Punto de la línea en la abscisa s y su tangente."""
        s = s % self.L
        i = int(np.searchsorted(self.s, s, side='right') - 1)
        return self.p[i] + self.tang[i] * (s - self.s[i]), self.tang[i]

    def separacion(self, s_delante, s_detras):
        """Distancia a lo largo de la línea; negativa si 'detrás' va delante."""
        ds = (s_delante - s_detras) % self.L
        return ds - self.L if ds > self.L / 2 else ds

    def avance(self, s_ant, s):
        """Avance con signo entre dos abscisas consecutivas (cruza el origen)."""
        ds = (s - s_ant) % self.L
        return ds - self.L if ds > self.L / 2 else ds
