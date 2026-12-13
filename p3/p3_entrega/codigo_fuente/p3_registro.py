#!/usr/bin/env python3
"""
Práctica 3 — Registros por paso (CSV).

Una fila por paso de control con, como mínimo, lo que pide el apartado 6.4
del enunciado: marca temporal, validez del carril, detección del guía,
observación normalizada, acciones y cmd_vel, configuración C1-C4, y lo
necesario para las métricas (recorrido completado sin intervención,
salidas de carril, contactos y paradas superadas):
  - en simulación, con la verdad del terreno (separación, error lateral,
    velocidad del guía...) que calcula p3_env.py;
  - en el robot real, con los EVENTOS que anota el operador por teclado
    (columna 'evento'), porque allí no hay verdad del terreno.

Lo usan --entrenar (p3_runs/<run>/pasos.csv, todo el entrenamiento),
--evaluar (p3_eval/<...>.csv, un archivo por evaluación) y --ejecutar.
p3_metricas.py y p3_figuras.py los leen sin necesidad de ROS.
"""

import csv
import os
import queue
import sys
import threading
import time

import gymnasium as gym

COLUMNAS = [
    # identificación
    't_unix', 't_s', 'entorno', 'configuracion', 'modo', 'politica', 'etiqueta', 'episodio', 'paso',
    'reinicio',
    # guía (percepción)
    'guia_visible', 'guia_x', 'guia_d_est_m', 'guia_vd_est_ms', 'guia_t_sin_s', 'guia_tamano',
    'guia_conf', 'guia_etiqueta', 'caja_cx', 'caja_cy', 'caja_w', 'caja_h',
    # carril (percepción)
    'carril_valido', 'carril_desplazamiento', 'carril_angulo', 'carril_curvatura', 'carril_t_sin_s',
    'imagen_edad_s', 'ir_frontal', 'pan_deg',
    # acción
    'v_ms', 'w_rads', 'v_cmd', 'w_cmd', 'parada_operativa',
    # verdad del terreno (sólo simulación)
    'separacion_m', 'error_lateral_m', 'en_carril', 'en_calzada', 'contacto', 'adelanta',
    'desviacion_deg', 'v_guia_ms', 'progreso_m', 'seg_x_m', 'seg_z_m', 'guia_x_m', 'guia_z_m',
    # recompensa (sólo simulación)
    'r', 'r_tarea', 'r_moldeado', 'r_castigo', 'c_sep', 'c_ori', 'c_carril',
    # fin y eventos
    'evento', 'causa',
]


def columnas(nombres_obs, n_accion):
    return COLUMNAS[:COLUMNAS.index('v_ms')] + ['obs_' + n for n in nombres_obs] + \
        ['accion_{}'.format(i) for i in range(n_accion)] + COLUMNAS[COLUMNAS.index('v_ms'):]


class RegistroCSV:
    """Escritor de filas con cabecera fija; vacía en disco cada 'cada' filas."""

    def __init__(self, ruta, cols, anadir=False, cada=20):
        os.makedirs(os.path.dirname(ruta) or '.', exist_ok=True)
        existe = anadir and os.path.exists(ruta) and os.path.getsize(ruta) > 0
        self.f = open(ruta, 'a' if existe else 'w', newline='', encoding='utf-8')
        self.w = csv.DictWriter(self.f, fieldnames=cols, extrasaction='ignore')
        if not existe:
            self.w.writeheader()
        self.ruta, self.cada, self.n = ruta, cada, 0

    def fila(self, d):
        self.w.writerow({k: _fmt(v) for k, v in d.items()})
        self.n += 1
        if self.n % self.cada == 0:
            self.f.flush()

    def cerrar(self):
        try:
            self.f.flush()
            self.f.close()
        except Exception:
            pass


def _fmt(v):
    if isinstance(v, float):
        return '' if v != v else '{:.5g}'.format(v)         # NaN -> vacío
    return v


class RegistroPasos(gym.Wrapper):
    """Envoltorio que escribe una fila por paso en un CSV (entrenamiento).

    Se coloca por debajo de Monitor de Stable-Baselines3. 'extra' añade
    columnas fijas (politica, etiqueta...). Con anadir=True continúa un
    registro anterior (al reanudar un entrenamiento).
    """

    def __init__(self, env, ruta, extra=None, anadir=False):
        super().__init__(env)
        base = env.unwrapped
        self.reg = RegistroCSV(ruta, columnas(base.nombres_obs, base.n_accion), anadir=anadir, cada=50)
        self.extra = extra or {}

    def step(self, accion):
        obs, r, term, trunc, info = self.env.step(accion)
        fila = dict(info.get('fila', {}), **self.extra)
        self.reg.fila(fila)
        return obs, r, term, trunc, info

    def close(self):
        self.reg.cerrar()
        return self.env.close()


class AnotadorTeclado:
    """Lee eventos del operador (tecla + Enter) en un hilo, sin bloquear.

    teclas: {'c': 'contacto', ...} del perfil real. pendientes() devuelve los
    eventos llegados desde la última llamada; se escriben en la columna
    'evento' del paso en curso (varios, separados por '|').
    """

    def __init__(self, teclas):
        self.teclas = teclas
        self.cola = queue.Queue()
        self.activo = sys.stdin is not None and sys.stdin.isatty()
        if self.activo:
            threading.Thread(target=self._leer, daemon=True).start()

    def ayuda(self):
        return '  '.join('{}+Enter = {}'.format(k, v) for k, v in self.teclas.items())

    def _leer(self):
        for linea in sys.stdin:
            self.cola.put((time.time(), linea.strip().lower()))

    def pendientes(self):
        """Eventos anotados desde la última llamada, como texto 'a|b'."""
        ev = []
        while not self.cola.empty():
            for car in self.cola.get()[1]:
                if car in self.teclas:
                    ev.append(self.teclas[car])
                    print('  [anotado: {}]'.format(self.teclas[car]))
        return '|'.join(ev)

    def esperar_enter(self, mensaje):
        """Descarta lo pendiente y espera a que el operador pulse Enter."""
        print(mensaje, flush=True)
        if not self.activo:
            input()
            return
        while not self.cola.empty():
            self.cola.get()
        self.cola.get()
