#!/usr/bin/env python3
"""
Práctica 3 — Figuras de la memoria a partir de los registros (sin ROS).

Todas llevan título, ejes con magnitud y unidad, y leyenda (apartado 6.1).

  python3 p3_figuras.py curvas --run p3_runs/sac_C4_s0 [--aleatoria p3_runs/aleatoria_C4] [--ventana 20]
  python3 p3_figuras.py recorrido --csv p3_eval/<archivo>.csv [--episodio 1] [--linea p3_linea_central.npy]
  python3 p3_figuras.py series --csv p3_eval/<archivo>.csv [--episodio 1]
  python3 p3_figuras.py calib-guia --csv calibracion/guia_sim.csv calibracion/guia_real.csv
  python3 p3_figuras.py calib-carril --csv calibracion/carril_sim.csv calibracion/carril_real.csv
  python3 p3_figuras.py tilt --csv calibracion/barrido_tilt_sim.csv
  python3 p3_figuras.py comparacion --csv "p3_eval/*real*.csv" --por etiqueta

Salen en figuras/ como PDF (vectorial, para la memoria) y PNG.
"""

import argparse
import csv
import glob
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUTA_FIG = 'figuras'
plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3, 'figure.dpi': 110})


def guardar(fig, nombre):
    os.makedirs(RUTA_FIG, exist_ok=True)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(RUTA_FIG, nombre + '.' + ext))
    plt.close(fig)
    print('-> {}/{}.pdf'.format(RUTA_FIG, nombre))


def leer_csv(ruta, saltar=0):
    with open(ruta, newline='', encoding='utf-8') as f:
        for _ in range(saltar):
            f.readline()
        return list(csv.DictReader(f))


def col(filas, k):
    out = []
    for f in filas:
        try:
            out.append(float(f.get(k, '')))
        except ValueError:
            out.append(np.nan)
    return np.array(out)


def media_movil(x, n):
    if len(x) < n:
        return np.array([np.mean(x[:i + 1]) for i in range(len(x))])
    c = np.cumsum(np.r_[0, x])
    ini = np.array([np.mean(x[:i + 1]) for i in range(n - 1)])
    return np.r_[ini, (c[n:] - c[:-n]) / n]


# =====================================================================

def fig_curvas(a):
    """Curva de aprendizaje: recompensa por episodio, duración y causas de fin."""
    mon = leer_csv(os.path.join(a.run, 'monitor.csv'), saltar=1)
    r, l = col(mon, 'r'), col(mon, 'l')
    causas = [f.get('causa', '') for f in mon]
    pasos = np.cumsum(l)
    fig, ax = plt.subplots(3, 1, figsize=(7.5, 8), sharex=True)
    ax[0].plot(pasos, r, '.', ms=2, alpha=0.3, color='C0', label='episodio')
    ax[0].plot(pasos, media_movil(r, a.ventana), color='C0', lw=2,
               label='media móvil ({} episodios)'.format(a.ventana))
    if a.aleatoria:
        ra = col(leer_csv(os.path.join(a.aleatoria, 'monitor.csv'), saltar=1), 'r')
        ax[0].axhline(np.mean(ra), color='C3', ls='--', label='política aleatoria (media)')
    ax[0].set_ylabel('Recompensa acumulada\npor episodio (adim.)')
    ax[0].set_title('Entrenamiento SAC — {}'.format(os.path.basename(a.run.rstrip('/\\'))))
    ax[0].legend(loc='lower right')
    ax[1].plot(pasos, l, '.', ms=2, alpha=0.3, color='C1', label='episodio')
    ax[1].plot(pasos, media_movil(l, a.ventana), color='C1', lw=2, label='media móvil')
    ax[1].set_ylabel('Duración del episodio\n(pasos de control)')
    ax[1].legend(loc='lower right')
    tipos = [c for c in ('tiempo', 'guia_perdido', 'contacto', 'fuera_calzada', 'adelanta', 'congelado')
             if c in causas] + sorted({c for c in causas} - {'tiempo', 'guia_perdido', 'contacto',
                                                             'fuera_calzada', 'adelanta', 'congelado'})
    frac = np.array([media_movil(np.array([c == t for c in causas], float), a.ventana) for t in tipos])
    ax[2].stackplot(pasos, frac * 100, labels=[t if t != 'tiempo' else 'tiempo (sin fallo)' for t in tipos],
                    alpha=0.85)
    ax[2].set_ylim(0, 100)
    ax[2].set_ylabel('Causa de fin (% de los\núltimos {} episodios)'.format(a.ventana))
    ax[2].set_xlabel('Pasos de entrenamiento acumulados')
    ax[2].legend(loc='upper left', fontsize=8, ncol=3)
    guardar(fig, 'curvas_' + os.path.basename(a.run.rstrip('/\\')))


def _episodio(a):
    filas = [f for f in leer_csv(a.csv) if str(f.get('episodio')) == str(a.episodio)]
    if not filas:
        raise SystemExit('No hay filas del episodio {} en {}'.format(a.episodio, a.csv))
    return filas


def fig_recorrido(a):
    """Vista cenital: trayectorias del seguidor y del guía sobre la línea central."""
    f = _episodio(a)
    sx, sz, gx, gz = col(f, 'seg_x_m'), col(f, 'seg_z_m'), col(f, 'guia_x_m'), col(f, 'guia_z_m')
    en = col(f, 'en_carril')
    fig, ax = plt.subplots(figsize=(7, 6.5))
    if a.linea and os.path.exists(a.linea):
        p = np.load(a.linea)
        ax.plot(p[:, 0], p[:, 1], color='0.6', lw=6, alpha=0.4, label='centro del carril (trayectoria del guía)')
    ax.plot(gx, gz, color='C2', lw=1.2, label='guía')
    ax.plot(sx, sz, color='C0', lw=1.2, label='seguidor')
    fuera = en == 0
    ax.plot(sx[fuera], sz[fuera], 'x', color='C3', ms=4, label='seguidor fuera del carril')
    con = col(f, 'contacto') == 1
    ax.plot(sx[con], sz[con], 'o', mfc='none', color='k', ms=7, label='contacto con el guía')
    ax.plot(sx[0], sz[0], 's', color='C0', ms=7, label='inicio del seguidor')
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('z (m)')
    ax.set_title('Recorrido {} — {} {} (fin: {})'.format(a.episodio, f[0].get('politica', ''),
                                                         f[0].get('configuracion', ''), f[-1].get('causa', '')))
    ax.legend(fontsize=8, loc='best')
    guardar(fig, 'recorrido_{}_ep{}'.format(os.path.basename(a.csv).replace('.csv', ''), a.episodio))


def _sombrear(ax, t, mascara, color, etiqueta):
    hecho = False
    ini = None
    for i, m in enumerate(np.r_[mascara, False]):
        if m and ini is None:
            ini = i
        if not m and ini is not None:
            ax.axvspan(t[ini], t[min(i, len(t) - 1)], color=color, alpha=0.18, lw=0,
                       label=None if hecho else etiqueta)
            hecho, ini = True, None


def fig_series(a):
    """Series temporales de un recorrido: separación, velocidades y carril."""
    f = _episodio(a)
    t = col(f, 't_s')
    sim = f[0].get('entorno') == 'sim'
    vg = col(f, 'v_guia_ms')
    parado = (vg < a.umbral_parada) if sim else np.zeros(len(t), bool)
    parada_op = np.array([bool(x.get('parada_operativa')) for x in f])
    fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    if sim:
        ax[0].plot(t, col(f, 'separacion_m'), color='C0', label='separación real')
    ax[0].plot(t, col(f, 'guia_d_est_m'), color='C1', lw=1, label='distancia estimada (tamaño aparente)')
    ax[0].axhspan(a.banda[0], a.banda[1], color='C2', alpha=0.12, label='banda de separación segura')
    ax[0].axhline(a.contacto, color='C3', ls='--', lw=1, label='contacto')
    _sombrear(ax[0], t, parado, 'k', 'guía parado')
    ax[0].set_ylabel('Distancia al guía (m)')
    ax[0].legend(fontsize=8, loc='upper right')
    ax[0].set_title('Recorrido {} — {} {} ({})'.format(a.episodio, f[0].get('politica', ''),
                                                       f[0].get('configuracion', ''), f[0].get('entorno', '')))
    if sim:
        ax[1].plot(t, vg, color='C2', label='velocidad real del guía')
    ax[1].plot(t, col(f, 'v_ms'), color='C0', label='velocidad lineal ordenada al seguidor')
    _sombrear(ax[1], t, parada_op, 'C3', 'parada operativa')
    _sombrear(ax[1], t, parado, 'k', 'guía parado')
    ax[1].set_ylabel('Velocidad (m/s)')
    ax[1].legend(fontsize=8, loc='upper right')
    ax[2].plot(t, col(f, 'carril_valido'), color='0.4', lw=1, label='validez del carril (0-1)')
    ax[2].plot(t, col(f, 'carril_desplazamiento'), color='C0', label='desplazamiento percibido (semianchos)')
    if sim:
        ax[2].plot(t, col(f, 'error_lateral_m') / a.semiancho, color='C1', lw=1,
                   label='error lateral real / semiancho ({:.3f} m)'.format(a.semiancho))
    ax[2].set_ylabel('Carril (adim.)')
    ax[2].set_xlabel('Tiempo desde el inicio del recorrido (s)')
    ax[2].legend(fontsize=8, loc='upper right')
    guardar(fig, 'series_{}_ep{}'.format(os.path.basename(a.csv).replace('.csv', ''), a.episodio))


def fig_calib_guia(a):
    """Distancia real frente al tamaño aparente del guía, en cada mundo, con su ajuste."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for i, ruta in enumerate(a.csv):
        f = leer_csv(ruta)
        d, t, g = col(f, 'd_real_m'), col(f, 'tamano'), col(f, 'giro_deg')
        c = g == 0 if np.any(g == 0) else np.ones(len(d), bool)
        nombre = os.path.basename(ruta).replace('.csv', '').replace('guia_', '')
        ax.plot(t[c], d[c], 'o', ms=4, color='C{}'.format(i), alpha=0.6, label='medidas ({})'.format(nombre))
        A = np.c_[np.ones(c.sum()), -np.log(t[c])]
        (lk, p), *_ = np.linalg.lstsq(A, np.log(d[c]), rcond=None)
        tt = np.linspace(t[c].min(), t[c].max(), 100)
        ax.plot(tt, np.exp(lk) * tt ** -p, color='C{}'.format(i),
                label='ajuste {}: d = {:.3f}·t^(-{:.2f})'.format(nombre, np.exp(lk), p))
    ax.set_xlabel('Tamaño aparente t del guía (fracción de la imagen)')
    ax.set_ylabel('Distancia real centro a centro (m)')
    ax.set_title('Calibración de la detección del guía')
    ax.legend(fontsize=8)
    guardar(fig, 'calibracion_guia')


def fig_calib_carril(a):
    """Desplazamiento percibido frente al error lateral real, en cada mundo."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for i, ruta in enumerate(a.csv):
        f = leer_csv(ruta)
        e, d, v = col(f, 'error_lateral_m'), col(f, 'desplazamiento'), col(f, 'validez')
        nombre = os.path.basename(ruta).replace('.csv', '').replace('carril_', '')
        ok = v > 0.3
        ax.plot(e[ok], d[ok], 'o', ms=5, color='C{}'.format(i), label='válidas ({})'.format(nombre))
        ax.plot(e[~ok], d[~ok], 'x', ms=5, color='C{}'.format(i), alpha=0.5, label='no válidas ({})'.format(nombre))
        if ok.sum() > 2:
            m, b = np.polyfit(e[ok], d[ok], 1)
            ee = np.linspace(e.min(), e.max(), 2)
            ax.plot(ee, m * ee + b, color='C{}'.format(i), lw=1, label='recta {}: {:+.1f}·e {:+.2f}'.format(nombre, m, b))
    ax.set_xlabel('Error lateral real e (m, + hacia el interior del anillo)')
    ax.set_ylabel('Desplazamiento percibido (semianchos de carril)')
    ax.set_title('Calibración de la percepción del carril')
    ax.legend(fontsize=8)
    guardar(fig, 'calibracion_carril')


def fig_tilt(a):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, ruta in enumerate(a.csv):
        f = leer_csv(ruta)
        n = os.path.basename(ruta).replace('.csv', '').replace('barrido_tilt_', '')
        ax.plot(col(f, 'tilt_deg'), col(f, 'validez_carril'), 'o-', color='C{}'.format(i),
                label='validez media del carril ({})'.format(n))
        ax.plot(col(f, 'tilt_deg'), col(f, 'guia_visible'), 's--', color='C{}'.format(i),
                label='fracción con el guía visible ({})'.format(n))
    ax.set_xlabel('Inclinación de la cámara, tilt (grados)')
    ax.set_ylabel('Fracción (0-1)')
    ax.set_title('Elección del tilt: carril frente a guía')
    ax.legend(fontsize=8)
    guardar(fig, 'barrido_tilt')


def fig_comparacion(a):
    """Métricas por grupo (p. ej. antes/después de reducir el reality gap)."""
    import p3_metricas
    rutas = sorted({r for p in a.csv for r in glob.glob(p)})
    ms = [p3_metricas.metricas_episodio(fs) for fs in p3_metricas.episodios(p3_metricas.leer(rutas)).values()]
    tabla = p3_metricas.agrupar(ms, tuple(a.por.split(',')))
    claves = [('pct_completados', '% recorridos sin\nintervención'),
              ('salidas_carril_por_recorrido', 'salidas de carril\npor recorrido'),
              ('contactos_por_recorrido', 'contactos\npor recorrido'),
              ('pct_paradas', '% paradas del\nguía superadas')]
    for f in tabla:
        f['pct_paradas'] = 100.0 * f['paradas_superadas'] / f['paradas'] if f['paradas'] else np.nan
    fig, ax = plt.subplots(1, len(claves), figsize=(11, 3.8))
    nombres = [' / '.join(str(f[k]) for k in a.por.split(',')) for f in tabla]
    for j, (k, titulo) in enumerate(claves):
        vals = [f[k] for f in tabla]
        ax[j].bar(range(len(vals)), vals, color=['C{}'.format(i) for i in range(len(vals))])
        ax[j].set_xticks(range(len(vals)))
        ax[j].set_xticklabels(['' for _ in vals])
        ax[j].set_title(titulo, fontsize=9)
        for i, v in enumerate(vals):
            if v == v:
                ax[j].text(i, v, '{:.1f}'.format(v), ha='center', va='bottom', fontsize=8)
    from matplotlib.patches import Patch
    fig.legend([Patch(color='C{}'.format(i)) for i in range(len(nombres))],
               ['{} (n = {})'.format(n, f['recorridos']) for n, f in zip(nombres, tabla)],
               loc='lower center', ncol=min(len(nombres), 4), fontsize=8)
    fig.suptitle('Métricas de seguimiento por {}'.format(a.por))
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    guardar(fig, 'comparacion_' + a.por.replace(',', '_'))


def main():
    ap = argparse.ArgumentParser(description='Figuras de la P3.')
    ap.add_argument('figura', choices=['curvas', 'recorrido', 'series', 'calib-guia', 'calib-carril',
                                       'tilt', 'comparacion'])
    ap.add_argument('--run')
    ap.add_argument('--aleatoria')
    ap.add_argument('--ventana', type=int, default=20)
    ap.add_argument('--csv', nargs='+')
    ap.add_argument('--episodio', default='1')
    ap.add_argument('--linea', default='p3_linea_central.npy')
    ap.add_argument('--por', default='etiqueta')
    ap.add_argument('--banda', type=float, nargs=2, default=[0.25, 0.50])
    ap.add_argument('--contacto', type=float, default=0.19)
    ap.add_argument('--semiancho', type=float, default=0.125)
    ap.add_argument('--umbral-parada', type=float, default=0.015)
    a = ap.parse_args()
    if a.csv and a.figura in ('recorrido', 'series'):
        a.csv = a.csv[0]
    {'curvas': fig_curvas, 'recorrido': fig_recorrido, 'series': fig_series, 'calib-guia': fig_calib_guia,
     'calib-carril': fig_calib_carril, 'tilt': fig_tilt, 'comparacion': fig_comparacion}[a.figura](a)


if __name__ == '__main__':
    main()
