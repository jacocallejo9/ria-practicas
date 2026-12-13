#!/usr/bin/env python3
"""
Práctica 3 — Figuras y tabla del reality gap para la memoria (sin ROS).

Complementa a p3_figuras.py con lo que hace falta para analizar el robot real:

  python3 p3_figuras_memoria.py fases      # tabla y figura ANTES / CALIBRADO / CALIBRADO+CERCA+FRENO
  python3 p3_figuras_memoria.py serie --csv p3_eval/<recorrido real>.csv
  python3 p3_figuras_memoria.py sim-distancia   # distancia estimada frente a la real en simulación

Las fases se definen por fecha y hora del registro (nombre del CSV), porque cada
una corresponde a un estado del perfil real:
  ANTES      9-dic: perfil real sin ajustar (perfil_real_antes.json).
  CALIBRADO  10-dic y 11-dic hasta las 16:15: motores, distancia del guía y
             umbrales/ancho del carril calibrados en el aula.
  CAL+CERCA+FRENO  11-dic desde las 19:34: además, distancia del guía de cerca
             (caja recortada, IR y memoria) y freno de distancia (seguridad).
Los recorridos entre las 16:16 y las 19:33 del 11-dic fueron pruebas de ajuste de
esos dos mecanismos con valores intermedios y no se asignan a ninguna fase.

Todas las métricas salen de los registros con la misma definición en las tres
fases; se promedian por recorrido (no por paso) para que un recorrido largo no
domine. "Contactos (IR)" cuenta los flancos de subida de la proximidad IR frontal
por encima de 0,65, la lectura medida con los robots tocándose (11-dic: 0,65-0,82),
y no depende de que el operador anotara el evento.
"""

import argparse
import csv
import glob
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from p3_figuras import guardar, leer_csv, col, _sombrear

plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3, 'figure.dpi': 110})

IR_CONTACTO = 0.65
FASES = (('ANTES', 'antes'), ('CALIBRADO', 'cal'), ('CAL+CERCA+FRENO', 'final'))
COLORES = {'antes': 'C3', 'cal': 'C1', 'final': 'C0'}


def fase_de(ruta):
    m = re.search(r'_(antes|despues)_(\d{8})-(\d{6})\.csv$', ruta)
    if not m:
        return None
    etiqueta, dia, hora = m.group(1), m.group(2), m.group(3)
    if etiqueta == 'antes':
        return 'antes'
    if dia == '20261210' or (dia == '20261211' and hora < '161500'):
        return 'cal'
    if dia == '20261211' and hora >= '193400':
        return 'final'
    return None


def metricas_recorrido(f):
    t = col(f, 't_s')                  # t_unix se guarda con 4 cifras: no sirve
    dur = float(np.nanmax(t)) if np.any(np.isfinite(t)) else 0.0
    ir = col(f, 'ir_frontal')
    sobre = np.nan_to_num(ir) >= IR_CONTACTO
    contactos = int(np.sum(sobre[1:] & ~sobre[:-1]) + (1 if len(sobre) and sobre[0] else 0))
    po = [x.get('parada_operativa', '') for x in f]
    vis = col(f, 'guia_visible')
    d = col(f, 'guia_d_est_m')
    ev = [x.get('evento', '') for x in f]
    return {
        'duracion_s': dur,
        'pasos': len(f),
        'periodo_s': dur / max(len(f) - 1, 1),
        'pct_guia_visible': 100.0 * np.nanmean(vis),
        'carril_valido': float(np.nanmean(col(f, 'carril_valido'))),
        'pct_sin_imagen': 100.0 * np.mean([p == 'sin_imagen' for p in po]),
        'pct_sin_carril_ni_guia': 100.0 * np.mean([p == 'sin_carril_ni_guia' for p in po]),
        'pct_seguridad_cerca': 100.0 * np.mean([p in ('ir', 'freno', 'distancia') for p in po]),
        'd_med_visible_m': float(np.nanmedian(d[vis > 0])) if np.any(vis > 0) else np.nan,
        'v_media_ms': float(np.nanmean(col(f, 'v_ms'))),
        'contactos_ir': contactos,
        'intervenciones': ev.count('intervencion'),
        'salidas_carril': ev.count('salida_carril'),
        'contactos_anotados': ev.count('contacto'),
    }


def recorridos(patron='p3_eval/*_real_*.csv'):
    out = []
    for ruta in sorted(glob.glob(patron)):
        fase = fase_de(ruta.replace('\\', '/'))
        if fase is None:
            continue
        filas = leer_csv(ruta)
        for ep in sorted({x['episodio'] for x in filas}, key=int):
            f = [x for x in filas if x['episodio'] == ep]
            if len(f) < 10:          # arranques fallidos de menos de ~5 s
                continue
            m = metricas_recorrido(f)
            m.update(fase=fase, archivo=os.path.basename(ruta), episodio=ep)
            out.append(m)
    return out


def fig_fases(a):
    rs = recorridos()
    claves = ['duracion_s', 'periodo_s', 'pct_guia_visible', 'carril_valido', 'pct_sin_imagen',
              'pct_sin_carril_ni_guia', 'pct_seguridad_cerca', 'd_med_visible_m', 'v_media_ms']
    filas = []
    for nombre, f in FASES:
        g = [r for r in rs if r['fase'] == f]
        minutos = sum(r['duracion_s'] for r in g) / 60.0
        fila = {'fase': nombre, 'recorridos': len(g), 'minutos': round(minutos, 1)}
        for k in claves:
            fila[k] = round(float(np.nanmean([r[k] for r in g])), 3)
        for k in ('contactos_ir', 'intervenciones', 'salidas_carril', 'contactos_anotados'):
            n = sum(r[k] for r in g)
            fila[k] = n
            fila[k + '_por_min'] = round(n / minutos, 3) if minutos else np.nan
        filas.append(fila)
    os.makedirs('calibracion', exist_ok=True)
    ruta = os.path.join('calibracion', 'tabla_reality_gap_fases.csv')
    with open(ruta, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    with open(os.path.join('calibracion', 'recorridos_reales_por_fase.csv'), 'w', newline='',
              encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rs[0].keys()))
        w.writeheader()
        w.writerows(rs)
    for fila in filas:
        print(fila)
    print('-> ' + ruta)

    # Figura: cuatro métricas por recorrido (puntos) y su media por fase (barra).
    paneles = (('pct_guia_visible', 'Guía visible\n(% de pasos)'),
               ('carril_valido', 'Validez media del carril\n(0-1)'),
               ('pct_sin_carril_ni_guia', 'Parada por falta de carril\ny de guía (% de pasos)'),
               ('contactos_ir', 'Contactos con el guía\npor minuto (IR ≥ 0,65)'))
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.6))
    rng = np.random.default_rng(0)
    for i, (k, titulo) in enumerate(paneles):
        for j, (nombre, f) in enumerate(FASES):
            g = [r for r in rs if r['fase'] == f]
            if k == 'contactos_ir':
                vals = [r[k] / max(r['duracion_s'] / 60.0, 1e-6) for r in g]
                media = sum(r[k] for r in g) / max(sum(r['duracion_s'] for r in g) / 60.0, 1e-6)
            else:
                vals = [r[k] for r in g]
                media = float(np.nanmean(vals))
            ax[i].bar(j, media, color=COLORES[f], alpha=0.35, width=0.7,
                      label='{} (n = {})'.format(nombre, len(g)) if i == 0 else None)
            ax[i].scatter(j + rng.uniform(-0.2, 0.2, len(vals)), vals, s=12, color=COLORES[f],
                          label='un recorrido' if (i == 0 and j == 0) else None)
            ax[i].text(j, media, '{:.2f}'.format(media) if media < 10 else '{:.0f}'.format(media),
                       ha='center', va='bottom', fontsize=8)
        ax[i].set_xticks(range(len(FASES)))
        ax[i].set_xticklabels(['ANTES', 'CAL.', 'CAL.+\nCERCA+FRENO'], fontsize=8)
        ax[i].set_title(titulo, fontsize=9)
    ax[0].set_ylabel('Valor (barra: media de la fase)')
    fig.suptitle('Reality gap: métricas del robot real por fase de ajuste (C4, misma iluminación)')
    fig.legend(loc='lower center', ncol=4, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    guardar(fig, 'reality_gap_fases')


def fig_serie(a):
    f = [x for x in leer_csv(a.csv) if x['episodio'] == str(a.episodio)]
    t = col(f, 't_s')
    po = np.array([x.get('parada_operativa', '') for x in f])
    vis = col(f, 'guia_visible') > 0
    fuente = np.array([x.get('guia_etiqueta', '') for x in f])
    fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    d = col(f, 'guia_d_est_m')
    ax[0].plot(t, np.where(vis, d, np.nan), 'o-', ms=2, lw=1, color='C0',
               label='distancia estimada (guía detectado)')
    cerca = np.array(['cerca_' in s for s in fuente])
    ax[0].plot(t, np.where(cerca, col(f, 'obs_guia_distancia'), np.nan), 'o', ms=3, color='C1',
               label='distancia de cerca (IR o memoria; guía no detectado)')
    ax[0].axhspan(0.25, 0.40, color='C3', alpha=0.10, label='zona de freno (0,25-0,40 m)')
    ax[0].set_ylabel('Distancia al guía (m)')
    ax[0].set_ylim(0, 1.2)
    ax[0].legend(fontsize=8, loc='upper right')
    ax[0].set_title('Recorrido real en C4 — {}'.format(os.path.basename(a.csv).replace('.csv', '')),
                    fontsize=10)
    ax[1].plot(t, col(f, 'v_ms'), color='C0', lw=1, label='v pedida por la política')
    ax[1].plot(t, np.where(po == '', col(f, 'v_ms'), np.where(po == 'freno', np.nan, 0.0)),
               color='k', lw=0.8, alpha=0.6, label='v aplicada (0 en parada)')
    _sombrear(ax[1], t, np.isin(po, ('freno', 'distancia')), 'C1', 'freno de distancia')
    _sombrear(ax[1], t, po == 'ir', 'C3', 'parada por IR')
    _sombrear(ax[1], t, np.isin(po, ('sin_carril_ni_guia', 'sin_imagen')), '0.5',
              'parada sin carril ni guía / sin imagen')
    ax[1].set_ylabel('Velocidad lineal (m/s)')
    ax[1].legend(fontsize=7, loc='upper right', ncol=2)
    ax[2].plot(t, col(f, 'carril_valido'), color='0.4', lw=1, label='validez del carril (0-1)')
    ax[2].plot(t, col(f, 'carril_desplazamiento'), color='C0', lw=1,
               label='desplazamiento percibido (semianchos)')
    ax[2].plot(t, col(f, 'ir_frontal'), color='C3', lw=1, label='proximidad IR frontal (0-1)')
    ax[2].set_ylabel('Carril e IR (adim.)')
    ax[2].set_xlabel('Tiempo desde el inicio del recorrido (s)')
    ax[2].legend(fontsize=8, loc='upper right')
    guardar(fig, 'serie_real_' + os.path.basename(a.csv).replace('.csv', ''))


def fig_sim_distancia(a):
    filas = leer_csv(a.run)
    filas = filas[len(filas) // 2:]          # segunda mitad del entrenamiento
    sep, dest, borde = [], [], []
    for x in filas:
        if x.get('caja_cy') and x.get('separacion_m') and x.get('guia_visible') == '1':
            sep.append(float(x['separacion_m']))
            dest.append(float(x['guia_d_est_m']))
            borde.append(float(x['caja_cy']) + float(x['caja_h']) / 2)
    sep, dest, borde = map(np.array, (sep, dest, borde))
    bins = np.arange(0.2, 1.01, 0.05)
    c = 0.5 * (bins[1:] + bins[:-1])
    med = [np.median(dest[(sep >= b0) & (sep < b1)]) if np.any((sep >= b0) & (sep < b1)) else np.nan
           for b0, b1 in zip(bins[:-1], bins[1:])]
    frac = [np.mean(borde[(sep >= b0) & (sep < b1)] >= 0.97) if np.any((sep >= b0) & (sep < b1)) else np.nan
            for b0, b1 in zip(bins[:-1], bins[1:])]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.scatter(sep[::20], dest[::20], s=3, alpha=0.2, color='C0', label='pasos (1 de cada 20)')
    ax.plot(c, med, 'o-', color='C1', label='mediana por intervalo de 5 cm')
    ax.plot([0.2, 1.0], [0.2, 1.0], 'k--', lw=1, label='estimación perfecta')
    ax.set_xlabel('Separación real centro a centro (m)')
    ax.set_ylabel('Distancia estimada (m)')
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(0.1, 1.2)
    ax2 = ax.twinx()
    ax2.bar(c, frac, width=0.04, color='C3', alpha=0.2, label='caja tocando el borde inferior')
    ax2.set_ylabel('Fracción de pasos con la caja recortada', color='C3')
    ax2.set_ylim(0, 1)
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc='upper left')
    ax.set_title('Simulación: distancia estimada frente a la real (segunda mitad del entrenamiento)',
                 fontsize=10)
    guardar(fig, 'sim_distancia_estimada')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('figura', choices=('fases', 'serie', 'sim-distancia'))
    ap.add_argument('--csv')
    ap.add_argument('--episodio', type=int, default=1)
    ap.add_argument('--run', default='p3_runs/sac_C4_s0/pasos.csv')
    a = ap.parse_args()
    {'fases': fig_fases, 'serie': fig_serie, 'sim-distancia': fig_sim_distancia}[a.figura](a)


if __name__ == '__main__':
    main()
