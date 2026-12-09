#!/usr/bin/env python3
"""
Práctica 3 — Observación normalizada de la política (sin ROS).

Es el ÚNICO sitio donde se decide qué ve la red y en qué orden. Todo sale
de sensores del Robobo (cámara, detector de objetos, IR) y de la acción
anterior; nada del simulador. El mismo código construye la observación en
simulación y en el robot real.

   i  nombre               rango     origen
   0  guia_visible         {0, 1}    detected_object vigente
   1  guia_x               [-1, 1]   centro de la caja (último visto si no)
   2  guia_distancia       [0, 1.5]  tamaño aparente -> m / distancia_ref
   3  guia_vel_distancia   [-1, 1]   derivada de la anterior (frenadas, paradas)
   4  guia_t_sin           [0, 1]    tiempo sin verlo / t_sin_guia_ref
   5  carril_valido        [0, 1]    indicador de validez del carril
   6  carril_desplazamiento[-1, 1]   centro del carril respecto al robot (semianchos)
   7  carril_angulo        [-1, 1]   ángulo al punto adelantado del centro
   8  carril_curvatura     [-1, 1]   curvatura del carril
   9  carril_t_sin         [0, 1]    tiempo sin carril válido / t_sin_carril_ref
  10  ir_frontal           [0, 1]    proximidad IR frontal máxima (contactos)
  11  v_anterior           [-1, 1]   acción lineal del paso anterior
  12  w_anterior           [-1, 1]   acción angular del paso anterior
 (13  pan                  [-1, 1]   posición del pan / max_deg, sólo con pan activo)

Cuando el carril no es válido sus variables conservan el último valor
válido y la red lo sabe por carril_valido y carril_t_sin; lo mismo con el
guía. Así una detección perdida no se confunde con "estoy centrado".
"""

import numpy as np

NOMBRES_BASE = ['guia_visible', 'guia_x', 'guia_distancia', 'guia_vel_distancia', 'guia_t_sin',
                'carril_valido', 'carril_desplazamiento', 'carril_angulo', 'carril_curvatura',
                'carril_t_sin', 'ir_frontal', 'v_anterior', 'w_anterior']
BAJO_BASE = [0, -1, 0, -1, 0, 0, -1, -1, -1, 0, 0, -1, -1]
ALTO_BASE = [1, 1, None, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]      # None: distancia_max_obs


def nombres_observacion(perfil):
    nombres = list(NOMBRES_BASE)
    if perfil['politica']['accion']['pan']['activo']:
        nombres.append('pan')
    return nombres


def limites_observacion(perfil):
    dmax = float(perfil['politica']['normalizacion']['distancia_max_obs'])
    bajo = list(BAJO_BASE)
    alto = [dmax if v is None else v for v in ALTO_BASE]
    if perfil['politica']['accion']['pan']['activo']:
        bajo.append(-1)
        alto.append(1)
    return np.array(bajo, np.float32), np.array(alto, np.float32)


def construir(perfil, guia, carril, t_sin_carril, ir_frontal, ultima_accion, pan_deg=0.0):
    """Vector de observación (float32) a partir de las percepciones.

    guia: salida de PercepcionGuia.actualizar(); carril: último resultado
    válido de DetectorCarril con su 'valido' actual; ultima_accion: acción
    normalizada del paso anterior (2 o 3 componentes).
    """
    n = perfil['politica']['normalizacion']
    obs = [
        guia['obs_visible'], guia['obs_x'], guia['obs_distancia'], guia['obs_vel_distancia'],
        guia['obs_t_sin'],
        carril['valido'], carril['desplazamiento'], carril['angulo'], carril['curvatura'],
        min(t_sin_carril / float(n['t_sin_carril_ref_s']), 1.0),
        ir_frontal, float(ultima_accion[0]), float(ultima_accion[1]),
    ]
    pan = perfil['politica']['accion']['pan']
    if pan['activo']:
        obs.append(float(np.clip(pan_deg / pan['max_deg'], -1.0, 1.0)))
    bajo, alto = limites_observacion(perfil)
    return np.clip(np.array(obs, np.float32), bajo, alto)
