#!/usr/bin/env python3
"""
Práctica 3 — Métricas del enunciado (apartado 4) a partir de los registros.

No necesita ROS: funciona en Windows sobre los CSV de p3_eval/.

Por recorrido (episodio de evaluación):
  completado      recorrido completado SIN INTERVENCIÓN.
                  Simulación: causa 'completado' (vueltas del perfil sobre la
                  línea central sin guía perdido, salida de calzada,
                  adelantamiento ni atasco).
                  Real: el operador ha anotado la vuelta ('v') y ninguna
                  intervención ('i').
  salidas_carril  número de salidas del carril (transiciones dentro -> fuera).
                  Simulación: verdad del terreno (|e| > ancho_carril/2).
                  Real: anotaciones 's' del operador.
  pct_fuera       % de pasos fuera del carril sobre el total (simulación).
  pct_fuera_perc  % de pasos con el carril válido y |desplazamiento| >= 0,95
                  según la PERCEPCIÓN: es la misma medida en los dos mundos,
                  y en simulación se puede contrastar con pct_fuera.
  contactos       contactos con el guía (transiciones a separación < contacto_m;
                  en real, anotaciones 'c').
  paradas         paradas del guía detectadas / superadas (detención sin
                  contacto y reanudación del seguimiento sin intervención
                  durante parada_superada_tras_s). En real, anotaciones 'p'/'f'.
  sep_media, pct_banda, carril_valido_medio, pct_parada_operativa.

Uso:
  python3 p3_metricas.py "p3_eval/*.csv"
  python3 p3_metricas.py "p3_eval/*.csv" --por etiqueta --csv tabla.csv   (antes/después)
"""

import argparse
import csv
import glob
import math
from collections import OrderedDict

import numpy as np

INTERVENCIONES = ('guia_perdido', 'fuera_calzada', 'adelanta', 'atasco')
PROTOCOLO_DEFECTO = {'banda_m': [0.25, 0.50], 'parada_guia_vel_ms': 0.015,
                     'parada_guia_min_s': 1.0, 'parada_superada_tras_s': 5.0}


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def leer(rutas):
    """Filas de varios CSV, con la columna 'archivo'."""
    filas = []
    for ruta in rutas:
        with open(ruta, newline='', encoding='utf-8') as f:
            for fila in csv.DictReader(f):
                fila['archivo'] = ruta
                filas.append(fila)
    return filas


def episodios(filas):
    """{(archivo, episodio): [filas ordenadas por paso]}."""
    eps = OrderedDict()
    for f in filas:
        eps.setdefault((f['archivo'], f.get('episodio', '')), []).append(f)
    for k in eps:
        eps[k].sort(key=lambda f: int(_f(f.get('paso')) if f.get('paso') else 0))
    return eps


def _transiciones(serie):
    """Número de veces que una serie booleana pasa a True (contando el inicio)."""
    n, ant = 0, False
    for v in serie:
        if v and not ant:
            n += 1
        ant = v
    return n


def paradas_guia(t, v_guia, contacto, t_fin, causa, p):
    """(detectadas, superadas, fallidas) a partir de la velocidad real del guía.

    Una parada (v_guia < parada_guia_vel_ms durante parada_guia_min_s) es:
      fallida   si hay contacto durante ella, o si el recorrido termina por
                intervención antes de parada_superada_tras_s tras reanudar;
      superada  si no hay contacto y el seguimiento continúa esos segundos
                tras reanudar (o el recorrido termina completado antes);
      no evaluable (no se cuenta) si el recorrido acaba por tiempo o
                interrupción antes de poder comprobarlo.
    """
    intervencion = causa in INTERVENCIONES
    thr, tmin, tras = p['parada_guia_vel_ms'], p['parada_guia_min_s'], p['parada_superada_tras_s']
    tramos, ini = [], None
    for i in range(len(t)):
        parado = not math.isnan(v_guia[i]) and v_guia[i] < thr
        if parado and ini is None:
            ini = i
        if (not parado or i == len(t) - 1) and ini is not None:
            fin = i                              # primera muestra en marcha (o la última)
            ultima_parada = i - 1 if not parado else i
            if t[ultima_parada] - t[ini] >= tmin:
                tramos.append((ini, fin, parado and i == len(t) - 1))
            ini = None
    det = sup = fall = 0
    for ini, fin, abierta in tramos:
        det += 1
        if any(contacto[ini:fin + 1]):
            fall += 1
        elif abierta or t[fin] + tras > t_fin:
            # El recorrido acabó durante la parada o justo después.
            if intervencion:
                fall += 1
            elif causa == 'completado' and not abierta:
                sup += 1
            else:
                det -= 1                     # no evaluable
        else:
            sup += 1
    return det, sup, fall


def metricas_episodio(fs, p=PROTOCOLO_DEFECTO):
    t = np.array([_f(f['t_s']) for f in fs])
    causa = fs[-1].get('causa') or 'interrumpido'
    m = OrderedDict(
        archivo=fs[0]['archivo'], politica=fs[0].get('politica', ''), etiqueta=fs[0].get('etiqueta', ''),
        entorno=fs[0].get('entorno', ''), configuracion=fs[0].get('configuracion', ''),
        episodio=fs[0].get('episodio', ''), pasos=len(fs), duracion_s=float(t[-1]) if len(t) else 0.0,
        causa=causa)
    valido = np.array([_f(f['carril_valido']) for f in fs])
    desp = np.array([_f(f['carril_desplazamiento']) for f in fs])
    m['carril_valido_medio'] = float(np.nanmean(valido))
    m['pct_fuera_perc'] = 100.0 * float(np.mean((valido > 0.3) & (np.abs(desp) >= 0.95)))
    m['pct_parada_operativa'] = 100.0 * float(np.mean([bool(f.get('parada_operativa')) for f in fs]))
    m['pct_guia_visible'] = 100.0 * float(np.nanmean([_f(f['guia_visible']) for f in fs]))

    if fs[0].get('entorno') == 'real':
        ev = '|'.join(f.get('evento', '') for f in fs).split('|')
        cuenta = {k: ev.count(k) for k in ('intervencion', 'contacto', 'salida_carril',
                                           'parada_superada', 'parada_fallida', 'vuelta')}
        m['completado'] = int(cuenta['vuelta'] >= 1 and cuenta['intervencion'] == 0)
        m['intervenciones'] = cuenta['intervencion']
        m['salidas_carril'] = cuenta['salida_carril']
        m['pct_fuera'] = float('nan')
        m['contactos'] = cuenta['contacto']
        m['paradas'] = cuenta['parada_superada'] + cuenta['parada_fallida']
        m['paradas_superadas'] = cuenta['parada_superada']
        m['sep_media_m'] = m['pct_banda'] = float('nan')
        return m

    en_carril = [f.get('en_carril') for f in fs]
    fuera = [v in ('0', 0, 'False') for v in en_carril]
    con_dato = [v not in ('', None) for v in en_carril]
    contacto = [_f(f.get('contacto')) == 1 for f in fs]
    sep = np.array([_f(f.get('separacion_m')) for f in fs])
    banda = p['banda_m']
    intervencion = causa in INTERVENCIONES
    m['completado'] = int(causa == 'completado')
    m['intervenciones'] = int(intervencion)
    m['salidas_carril'] = _transiciones(fuera)
    m['pct_fuera'] = 100.0 * sum(fuera) / max(sum(con_dato), 1) if any(con_dato) else float('nan')
    m['contactos'] = _transiciones(contacto)
    det, sup, _ = paradas_guia(t, np.array([_f(f.get('v_guia_ms')) for f in fs]), contacto,
                               float(t[-1]), causa, p)
    m['paradas'], m['paradas_superadas'] = det, sup
    m['sep_media_m'] = float(np.nanmean(sep))
    m['pct_banda'] = 100.0 * float(np.nanmean((sep >= banda[0]) & (sep <= banda[1])))
    return m


def agrupar(ms, por=('entorno', 'configuracion', 'politica', 'etiqueta')):
    grupos = OrderedDict()
    for m in ms:
        grupos.setdefault(tuple(m[k] for k in por), []).append(m)
    tabla = []
    for clave, g in grupos.items():
        fila = OrderedDict(zip(por, clave))
        n = len(g)
        fila['recorridos'] = n
        fila['completados'] = sum(m['completado'] for m in g)
        fila['pct_completados'] = 100.0 * fila['completados'] / n
        fila['duracion_media_s'] = float(np.mean([m['duracion_s'] for m in g]))
        for k in ('salidas_carril', 'contactos'):
            fila[k + '_por_recorrido'] = float(np.mean([m[k] for m in g]))
        for k in ('pct_fuera', 'pct_fuera_perc', 'sep_media_m', 'pct_banda', 'carril_valido_medio',
                  'pct_parada_operativa', 'pct_guia_visible'):
            vals = [m[k] for m in g if not (isinstance(m[k], float) and math.isnan(m[k]))]
            fila[k] = float(np.mean(vals)) if vals else float('nan')
        fila['paradas'] = sum(m['paradas'] for m in g)
        fila['paradas_superadas'] = sum(m['paradas_superadas'] for m in g)
        tabla.append(fila)
    return tabla


def imprimir(tabla):
    if not tabla:
        print('(sin datos)')
        return
    cols = list(tabla[0].keys())
    fmt = lambda v: '{:.2f}'.format(v) if isinstance(v, float) else str(v)
    anchos = [max(len(c), *(len(fmt(f[c])) for f in tabla)) for c in cols]
    print('  '.join(c.ljust(a) for c, a in zip(cols, anchos)))
    for f in tabla:
        print('  '.join(fmt(f[c]).ljust(a) for c, a in zip(cols, anchos)))


def escribir(tabla, ruta):
    with open(ruta, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(tabla[0].keys()))
        w.writeheader()
        w.writerows(tabla)


def main():
    ap = argparse.ArgumentParser(description='Métricas de los recorridos (apartado 4).')
    ap.add_argument('patrones', nargs='+', help='CSV de evaluación (admite comodines)')
    ap.add_argument('--perfil', default='perfil_sim.json', help='para los umbrales del protocolo')
    ap.add_argument('--por', default='entorno,configuracion,politica,etiqueta')
    ap.add_argument('--episodios', action='store_true', help='imprime también cada recorrido')
    ap.add_argument('--csv', default=None, help='guarda la tabla agrupada')
    a = ap.parse_args()
    rutas = sorted({r for p in a.patrones for r in glob.glob(p)})
    if not rutas:
        raise SystemExit('No hay archivos.')
    p = dict(PROTOCOLO_DEFECTO)
    try:
        import p3_comun
        p.update(p3_comun.cargar_perfil(a.perfil)['simulador']['protocolo'])
    except Exception:
        pass
    ms = [metricas_episodio(fs, p) for fs in episodios(leer(rutas)).values()]
    if a.episodios:
        imprimir(ms)
        print()
    tabla = agrupar(ms, tuple(a.por.split(',')))
    imprimir(tabla)
    if a.csv:
        escribir(tabla, a.csv)
        print('\nTabla guardada en ' + a.csv)


if __name__ == '__main__':
    main()
