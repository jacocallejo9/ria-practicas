#!/usr/bin/env python3
"""
Práctica 3 — Entrenamiento (SAC), evaluación y ejecución de la política.

El entorno se elige SÓLO con el perfil: el código es el mismo en simulación
y en el robot real.

  python3 p3_entrenar.py --comprobar     [--perfil perfil_sim.json]
  python3 p3_entrenar.py --aleatorio     --episodios 10 --etiqueta C4
  python3 p3_entrenar.py --entrenar      --etiqueta C4 --semilla 0 [--pasos 120000] [--reanudar]
  python3 p3_entrenar.py --evaluar       --modelo p3_runs/sac_C4_s0 --configuracion C4 --episodios 5 [--etiqueta antes]
  python3 p3_entrenar.py --evaluar       --perfil perfil_real.json --modelo p3_runs/sac_C4_s0 --configuracion C4 --episodios 3
  python3 p3_entrenar.py --ejecutar      --perfil perfil_real.json --modelo p3_runs/sac_C4_s0

Igual que en la P1 y la P2: el puente robobo_ros2 se lanza en otra terminal
y todo lo demás se ejecuta con python3.

--------------------------------------------------------------------
ENTRENAMIENTO Y REANUDACIÓN
--------------------------------------------------------------------
Cada entrenamiento vive en p3_runs/<algoritmo>_<etiqueta>_s<semilla>/:
  perfil.json      copia del perfil con el que se entrena (y la línea central)
  meta.json        contrato de la política: nombres de la observación,
                   dimensiones de la acción y normalización; objetivo de pasos
  monitor.csv      una fila por episodio (recompensa, longitud, causa)
  pasos.csv        una fila por paso (registro completo del apartado 6.4)
  checkpoints/     modelo cada 'checkpoint_cada' pasos y el búfer de
                   repetición del último (para reanudar sin perder experiencia)
  modelo.zip       modelo final (y modelo_buffer.pkl)

--reanudar continúa desde el checkpoint más reciente (modelo y búfer de
repetición) hasta el objetivo de pasos de meta.json; con --pasos mayor se
amplía el entrenamiento. Es la versión de la P3 del --continuar de la P1.
Si el entrenamiento se corta (Ctrl-C, el puente o RoboboSim se caen), se
vuelve a lanzar el puente si hace falta y se repite la misma orden con
--reanudar. Códigos de salida: 0 terminado; 130 Ctrl-C; 3 error.
"""

import argparse
import glob
import json
import os
import re
import shutil
import sys
import time

import numpy as np

import p3_comun
from p3_comun import cargar_perfil, guardar_perfil, es_simulacion

RUTA_RUNS = 'p3_runs'
RUTA_EVAL = 'p3_eval'


# =====================================================================
# Utilidades
# =====================================================================

def nombre_run(a):
    return '{}_{}_s{}'.format(a.algoritmo, a.etiqueta or 'sin_etiqueta', a.semilla)


def crear_env(perfil, a, modo, pasos_max=None, aleatorizar=None):
    from p3_env import SeguidorEnv
    return SeguidorEnv(perfil, modo=modo, configuracion=a.configuracion, pasos_max=pasos_max,
                       verbose=a.detalle, aleatorizar=aleatorizar)


def meta_politica(perfil, env, extra=None):
    m = {'nombres_obs': env.nombres_obs, 'n_accion': env.n_accion,
         'contrato': p3_comun.contrato_politica(perfil)}
    m.update(extra or {})
    return m


def directorio_modelo(ruta):
    """Carpeta del run a partir de la carpeta, modelo.zip o un checkpoint."""
    ruta = ruta.rstrip('/\\')
    if os.path.isdir(ruta):
        return ruta
    d = os.path.dirname(ruta)
    return os.path.dirname(d) if os.path.basename(d) == 'checkpoints' else d


def archivo_modelo(ruta):
    if os.path.isdir(ruta):
        ruta = os.path.join(ruta, 'modelo.zip')
    return ruta if ruta.endswith('.zip') else ruta + '.zip'


def ultimo_checkpoint(directorio):
    """(ruta del modelo, ruta del búfer o None, pasos) más reciente del run."""
    candidatos = []
    for r in glob.glob(os.path.join(directorio, 'checkpoints', 'modelo_*_steps.zip')):
        m = re.search(r'modelo_(\d+)_steps\.zip$', r)
        if m:
            n = int(m.group(1))
            b = os.path.join(directorio, 'checkpoints', 'modelo_replay_buffer_{}_steps.pkl'.format(n))
            candidatos.append((n, r, b if os.path.exists(b) else None))
    final = os.path.join(directorio, 'modelo.zip')
    if os.path.exists(final):
        try:
            with open(os.path.join(directorio, 'estado.json')) as f:
                n = int(json.load(f).get('pasos', 0))
        except Exception:
            n = 0
        b = os.path.join(directorio, 'modelo_buffer.pkl')
        candidatos.append((n, final, b if os.path.exists(b) else None))
    if not candidatos:
        return None, None, 0
    n, r, b = max(candidatos, key=lambda c: c[0])
    return r, b, n


def comprobar_contrato(perfil, directorio, forzar=False):
    """El modelo sólo vale con la misma observación y acción con las que se entrenó."""
    ruta = os.path.join(directorio, 'meta.json')
    if not os.path.exists(ruta):
        print('AVISO: {} no existe; no se puede comprobar la compatibilidad del perfil.'.format(ruta))
        return
    with open(ruta, encoding='utf-8') as f:
        meta = json.load(f)
    dif = p3_comun.diferencias_contrato(meta['contrato'], p3_comun.contrato_politica(perfil))
    if dif:
        texto = ('El perfil {} no es compatible con el modelo de {}: difieren {}. La observación '
                 'o la acción no significarían lo mismo.'.format(perfil['_ruta'], directorio, ', '.join(dif)))
        if not forzar:
            raise SystemExit(texto + ' (--forzar para ignorarlo)')
        print('AVISO: ' + texto)


# =====================================================================
# SAC con calentamiento dirigido
# =====================================================================

def clase_sac_con_calentamiento(c, nombres_obs):
    """SAC cuyos primeros c['pasos'] pasos llenan el búfer avanzando.

    Las acciones uniformes del calentamiento de SAC pierden al guía y salen
    del carril en pocos pasos: el búfer se llenaría de fracasos. Aquí la
    velocidad es uniforme en c['v'] y el giro va hacia el guía y hacia el
    centro del carril (con ruido). Es sólo EXPLORACIÓN para los primeros
    datos: después actúa la política y esto no se vuelve a usar.
    """
    from stable_baselines3 import SAC
    i_vis, i_x = nombres_obs.index('guia_visible'), nombres_obs.index('guia_x')
    i_val, i_des = nombres_obs.index('carril_valido'), nombres_obs.index('carril_desplazamiento')

    class SACConCalentamiento(SAC):
        def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
            if self.num_timesteps >= c['pasos']:
                return super()._sample_action(learning_starts, action_noise, n_envs)
            rng = np.random.default_rng()
            obs = np.asarray(self._last_obs).reshape(n_envs, -1)
            acciones = []
            for o in obs:
                w = rng.uniform(-c['ruido_w'], c['ruido_w'])
                if o[i_vis] > 0.5:                   # x > 0: guía a la derecha -> w < 0
                    w -= c['ganancia_giro_guia'] * float(o[i_x])
                if o[i_val] > 0.3:                   # centro a la derecha -> w < 0
                    w -= c['ganancia_giro_carril'] * float(o[i_des])
                a = [rng.uniform(*c['v']), np.clip(w, -1.0, 1.0)]
                a += [0.0] * (self.action_space.shape[0] - 2)
                acciones.append(a)
            sin_escala = np.array(acciones, dtype=np.float32)
            escalada = self.policy.scale_action(sin_escala)
            return self.policy.unscale_action(escalada), escalada

    return SACConCalentamiento


def callback_buffer_reciente(directorio):
    """Borra los búferes de checkpoints antiguos (sólo se guarda el último)."""
    from stable_baselines3.common.callbacks import BaseCallback

    class Limpieza(BaseCallback):
        def _on_step(self):
            if self.n_calls % 500 == 0:
                bs = sorted(glob.glob(os.path.join(directorio, 'checkpoints', 'modelo_replay_buffer_*_steps.pkl')),
                            key=lambda r: int(re.search(r'_(\d+)_steps', r).group(1)))
                for r in bs[:-1]:
                    try:
                        os.remove(r)
                    except OSError:
                        pass
            return True

    return Limpieza()


# =====================================================================
# --entrenar
# =====================================================================

def modo_entrenar(a):
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList
    from p3_registro import RegistroPasos

    directorio = os.path.join(RUTA_RUNS, nombre_run(a))
    os.makedirs(directorio, exist_ok=True)
    ruta_perfil = os.path.join(directorio, 'perfil.json')
    reanudar = a.reanudar and os.path.exists(ruta_perfil)
    if reanudar:
        perfil = cargar_perfil(ruta_perfil)            # el mismo con el que empezó
        perfil['_ruta'] = ruta_perfil
    else:
        if os.path.exists(os.path.join(directorio, 'meta.json')) and not a.sobrescribir:
            raise SystemExit('Ya existe {}. Usa --reanudar para continuarlo o --sobrescribir.'.format(directorio))
        perfil = cargar_perfil(a.perfil)
        if not es_simulacion(perfil):
            raise SystemExit('Se entrena en simulación: el perfil debe tener "entorno": "sim".')
        guardar_perfil(perfil, ruta_perfil)
        linea = perfil['simulador'].get('archivo_linea_central')
        if linea and os.path.exists(linea):
            shutil.copy(linea, directorio)
    ent = perfil['simulador']['entrenamiento']
    objetivo = a.pasos or ent['pasos_totales']

    # Al reanudar el perfil copiado apunta a la línea central de la carpeta del run.
    linea = perfil['simulador'].get('archivo_linea_central')
    if linea and not os.path.exists(linea):
        cand = os.path.join(directorio, os.path.basename(linea))
        if os.path.exists(cand):
            perfil['simulador']['archivo_linea_central'] = cand

    env = crear_env(perfil, a, 'entrenamiento')
    ruta_mon = os.path.join(directorio, 'monitor.csv')
    if reanudar and os.path.exists(ruta_mon):
        # Que la numeración de episodios de pasos.csv continúe la anterior.
        with open(ruta_mon, encoding='utf-8') as f:
            env.episodio = max(sum(1 for _ in f) - 2, 0)
    ruta_meta = os.path.join(directorio, 'meta.json')
    if reanudar and os.path.exists(ruta_meta):
        with open(ruta_meta, encoding='utf-8') as f:
            meta = json.load(f)
        objetivo = a.pasos or meta.get('pasos_objetivo', objetivo)
        if objetivo != meta.get('pasos_objetivo'):
            meta['pasos_objetivo'] = objetivo          # se amplía (o reduce) el entrenamiento
            with open(ruta_meta, 'w', encoding='utf-8') as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
    else:
        meta = meta_politica(perfil, env, {'algoritmo': a.algoritmo, 'semilla': a.semilla,
                                           'etiqueta': a.etiqueta, 'configuracion': a.configuracion,
                                           'pasos_objetivo': objetivo,
                                           'inicio': time.strftime('%Y-%m-%d %H:%M:%S')})
        with open(ruta_meta, 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    codigo = 0
    modelo = None
    try:
        env_reg = RegistroPasos(env, os.path.join(directorio, 'pasos.csv'),
                                extra={'politica': nombre_run(a), 'etiqueta': a.etiqueta},
                                anadir=reanudar)
        env_mon = Monitor(env_reg, directorio, info_keywords=('causa',), override_existing=not reanudar)
        tb = directorio if _hay_tensorboard() else None
        hiper = dict(ent['hiper_sac'])
        red = hiper.pop('red', [256, 256])
        hiper['gamma'] = perfil['simulador']['recompensa']['gamma']
        cal = ent.get('calentamiento', {})
        Algoritmo = clase_sac_con_calentamiento(cal, env.nombres_obs) if cal.get('activo') else None
        if Algoritmo is None:
            from stable_baselines3 import SAC as Algoritmo

        ruta_ck, ruta_buf, pasos_ck = ultimo_checkpoint(directorio) if reanudar else (None, None, 0)
        if ruta_ck:
            print('Reanudando desde {} ({} pasos)'.format(ruta_ck, pasos_ck))
            modelo = Algoritmo.load(ruta_ck, env=env_mon, tensorboard_log=tb)
            if ruta_buf:
                modelo.load_replay_buffer(ruta_buf)
                print('Búfer de repetición cargado ({} transiciones).'.format(modelo.replay_buffer.size()))
            else:
                print('AVISO: sin búfer guardado; se reanuda con el búfer vacío.')
        else:
            modelo = Algoritmo('MlpPolicy', env_mon, verbose=1, seed=a.semilla, tensorboard_log=tb,
                               policy_kwargs=dict(net_arch=red), **hiper)
        restantes = objetivo - modelo.num_timesteps
        if restantes <= 0:
            print('El entrenamiento ya ha llegado a {} pasos.'.format(objetivo))
            return 0
        callbacks = [CheckpointCallback(save_freq=a.cada or ent['checkpoint_cada'],
                                        save_path=os.path.join(directorio, 'checkpoints'),
                                        name_prefix='modelo', save_replay_buffer=True),
                     callback_buffer_reciente(directorio)]
        pt = ent.get('parada_temprana', {})
        if pt.get('activa') and not a.sin_parada:
            callbacks.append(crear_parada_temprana(pt))
        print('\nEntrenando SAC hasta {} pasos (faltan {}), semilla {} -> {}'.format(
            objetivo, restantes, a.semilla, directorio))
        print('Obs ({}): {}'.format(len(env.nombres_obs), ', '.join(env.nombres_obs)))
        print('Ctrl-C para parar (se guarda el modelo).\n')
        t0, n0 = time.time(), modelo.num_timesteps
        try:
            modelo.learn(total_timesteps=restantes, callback=CallbackList(callbacks),
                         tb_log_name='tb', reset_num_timesteps=False, log_interval=10)
        except KeyboardInterrupt:
            print('\nInterrumpido por el usuario.')
            codigo = 130
        except Exception as e:                       # puente caído, simulador cerrado...
            print('\nEntrenamiento interrumpido por un error: {!r}'.format(e))
            codigo = 3
        hechos = max(modelo.num_timesteps - n0, 1)
        print('{} pasos en {:.1f} min ({:.3f} s/paso)'.format(
            hechos, (time.time() - t0) / 60, (time.time() - t0) / hechos))
    finally:
        if modelo is not None:
            ruta = os.path.join(directorio, 'modelo')
            try:
                modelo.save(ruta)
                modelo.save_replay_buffer(ruta + '_buffer')
            except Exception as e:
                # Se reanudará desde el último checkpoint, que sí está completo.
                print('No se pudo guardar el modelo final: {!r}'.format(e))
                codigo = codigo or 3
                for r in (ruta + '.zip', ruta + '_buffer.pkl'):
                    if os.path.exists(r):
                        os.remove(r)
            guardado = os.path.exists(ruta + '.zip')
            pasos = int(modelo.num_timesteps) if guardado else ultimo_checkpoint(directorio)[2]
            terminado = guardado and pasos >= objetivo and codigo == 0
            with open(os.path.join(directorio, 'estado.json'), 'w') as f:
                json.dump({'pasos': pasos, 'objetivo': int(objetivo), 'terminado': bool(terminado),
                           'fecha': time.strftime('%Y-%m-%d %H:%M:%S')}, f)
            if guardado:
                print('Modelo guardado en {}.zip ({} pasos de {}).'.format(ruta, pasos, objetivo))
        try:
            env.close()
        except Exception:
            pass
    return codigo


def _hay_tensorboard():
    try:
        import tensorboard  # noqa: F401
        return True
    except ImportError:
        return False


def crear_parada_temprana(p):
    """Para por éxito: pct_completos % de los últimos episodios llegan al
    límite de pasos sin fallar (desactivada por defecto: así se llega al
    objetivo de pasos y quedan todos los checkpoints para comparar)."""
    from collections import deque
    from stable_baselines3.common.callbacks import BaseCallback

    class ParadaTemprana(BaseCallback):
        def __init__(self):
            super().__init__()
            self.ventana = deque(maxlen=p['ventana_episodios'])

        def _on_step(self):
            for info in self.locals.get('infos', []):
                ep = info.get('episode')
                if ep is not None and info.get('causa') != 'congelado':
                    self.ventana.append(info.get('causa') == 'tiempo')
            if len(self.ventana) == self.ventana.maxlen and self.num_timesteps >= p['pasos_minimos'] \
                    and 100.0 * np.mean(self.ventana) >= p['pct_completos']:
                print('\n*** Parada temprana por éxito en el paso {} ***'.format(self.num_timesteps))
                return False
            return True

    return ParadaTemprana()


# =====================================================================
# Política entrenada
# =====================================================================

def cargar_politica(a, perfil, env):
    """(función obs -> acción, nombre)."""
    ruta = a.modelo or perfil['politica']['modelo']
    if ruta == 'aleatoria':
        return (lambda obs: env.action_space.sample()), 'aleatoria'
    from stable_baselines3 import SAC
    d = directorio_modelo(ruta)
    comprobar_contrato(perfil, d, a.forzar)
    archivo = archivo_modelo(ruta)
    modelo = SAC.load(archivo, device='cpu')
    if modelo.observation_space.shape != env.observation_space.shape:
        raise SystemExit('El modelo espera observaciones de dimensión {} y el entorno da {}.'.format(
            modelo.observation_space.shape, env.observation_space.shape))
    nombre = os.path.basename(d)
    if not archivo.endswith('modelo.zip'):
        nombre += '_' + os.path.basename(archivo).replace('.zip', '')
    print('Política: {}'.format(archivo))
    return (lambda obs: modelo.predict(obs, deterministic=True)[0]), nombre


# =====================================================================
# --evaluar / --ejecutar / --aleatorio
# =====================================================================

def modo_evaluar(a, sin_fin=False):
    """Protocolo de evaluación.

    Simulación: cada recorrido empieza reiniciando la escena (con el
    arranque del perfil) y termina al completar las vueltas del protocolo,
    por intervención o por tiempo; las métricas salen de la verdad del
    terreno. La configuración del guía (C1-C4) se pone a mano en RoboboSim.

    Real: el operador coloca el robot y pulsa Enter; durante el recorrido
    anota los eventos con el teclado (v = vuelta completada, i =
    intervención, c = contacto, s = salida de carril, p / f = parada del
    guía superada / fallida, x = terminar). 'v', 'i' o 'x' terminan el
    recorrido.
    """
    from p3_registro import RegistroCSV, AnotadorTeclado, columnas
    import p3_metricas
    perfil = cargar_perfil(a.perfil)
    sim = es_simulacion(perfil)
    env = crear_env(perfil, a, 'ejecucion' if sin_fin else 'evaluacion')
    politica, nombre = cargar_politica(a, perfil, env)
    anot = None if sim else AnotadorTeclado(perfil['real']['teclas'])
    if sim and not a.sin_pausa:
        input('\nConfigura el guía en RoboboSim como {} (C4: modo variable con paradas), pulsa '
              'Apply, vuelve aquí, pulsa Enter y deja la ventana del simulador en primer plano... '
              .format(a.configuracion))
    fecha = time.strftime('%Y%m%d-%H%M%S')
    ruta = os.path.join(RUTA_EVAL, '{}_{}_{}{}_{}{}.csv'.format(
        nombre, a.configuracion, perfil['entorno'], '_' + a.etiqueta if a.etiqueta else '', fecha,
        '_ejecucion' if sin_fin else ''))
    reg = RegistroCSV(ruta, columnas(env.nombres_obs, env.n_accion))
    extra = {'politica': nombre, 'etiqueta': a.etiqueta}
    n_ep = 10 ** 9 if sin_fin else (a.episodios or 1)
    try:
        for ep in range(1, n_ep + 1):
            if sim:
                obs, _ = env.reset()
            else:
                anot.esperar_enter('\n[Recorrido {}] Coloca el seguidor detrás del guía y pulsa Enter '
                                   'para empezar. Durante el recorrido: {}'.format(ep, anot.ayuda()))
                obs, _ = env.reset(options={'reinicio': 'ninguno'})
            causa, t, pasos = '', 0.0, 0
            try:
                while not causa:
                    obs, r, term, trunc, info = env.step(politica(obs))
                    pasos += 1
                    t = info['t']
                    fila = dict(info['fila'], **extra)
                    if anot is not None:
                        ev = anot.pendientes()
                        fila['evento'] = ev
                        if 'intervencion' in ev:
                            causa = 'intervencion'
                        elif 'vuelta' in ev and not sin_fin:
                            causa = 'completado'
                        elif 'fin' in ev:
                            causa = 'fin'
                        fila['causa'] = causa
                    elif term or trunc:
                        causa = info['causa'] or 'otra'
                    reg.fila(fila)
            except KeyboardInterrupt:
                reg.fila(dict(extra, episodio=env.episodio, paso=pasos + 1, causa='interrumpido',
                              entorno=perfil['entorno'], configuracion=a.configuracion))
                raise
            finally:
                env.robot.detener()
            print('Recorrido {}: {} a los {:.1f} s ({} pasos)'.format(ep, causa, t, pasos))
            if causa == 'congelado':
                print('  El simulador se congeló: este recorrido no vale.')
            if causa == 'fin':
                break
    except KeyboardInterrupt:
        print('\nEvaluación interrumpida.')
    finally:
        reg.cerrar()
        env.close()
    print('\nRegistro: ' + ruta)
    filas = p3_metricas.leer([ruta])
    if filas:
        p = perfil['simulador']['protocolo'] if sim else p3_metricas.PROTOCOLO_DEFECTO
        ms = [p3_metricas.metricas_episodio(fs, p) for fs in p3_metricas.episodios(filas).values()]
        p3_metricas.imprimir(p3_metricas.agrupar(ms))


def modo_aleatorio(a):
    """Línea base: política uniforme, con el mismo registro que el entrenamiento."""
    from stable_baselines3.common.monitor import Monitor
    from p3_registro import RegistroPasos
    perfil = cargar_perfil(a.perfil)
    directorio = os.path.join(RUTA_RUNS, 'aleatoria_{}'.format(a.etiqueta or 'sin_etiqueta'))
    os.makedirs(directorio, exist_ok=True)
    env = crear_env(perfil, a, 'entrenamiento')
    env_m = Monitor(RegistroPasos(env, os.path.join(directorio, 'pasos.csv'),
                                  extra={'politica': 'aleatoria', 'etiqueta': a.etiqueta}),
                    directorio, info_keywords=('causa',))
    try:
        for ep in range(a.episodios or 10):
            env_m.reset()
            fin, n, R = False, 0, 0.0
            while not fin:
                _, r, term, trunc, info = env_m.step(env.action_space.sample())
                n, R, fin = n + 1, R + r, term or trunc
            print('episodio {}: {} pasos, R = {:.2f}, {}'.format(ep + 1, n, R, info['causa']))
    except KeyboardInterrupt:
        pass
    finally:
        env_m.close()


def modo_comprobar(a):
    """check_env de Stable-Baselines3 y unos pasos aleatorios con todo impreso.

    (El de Gymnasium 1.x exige pasos deterministas con la misma semilla,
    imposible con un robot en tiempo real.)"""
    from stable_baselines3.common.env_checker import check_env
    perfil = cargar_perfil(a.perfil)
    a.detalle = True
    env = crear_env(perfil, a, 'entrenamiento', pasos_max=30)
    try:
        check_env(env, warn=True)
        print('check_env: correcto.')
        obs, _ = env.reset()
        for nombre, v in zip(env.nombres_obs, obs):
            print('  {:22s} {:+.3f}'.format(nombre, v))
        for _ in range(15):
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            if term or trunc:
                env.reset()
    finally:
        env.close()


# =====================================================================

def main():
    ap = argparse.ArgumentParser(description='P3 de RIA: seguimiento del guía en RoboboCity (SAC).')
    modo = ap.add_mutually_exclusive_group(required=True)
    for m in ('comprobar', 'aleatorio', 'entrenar', 'evaluar', 'ejecutar'):
        modo.add_argument('--' + m, action='store_true')
    ap.add_argument('--perfil', default='perfil_sim.json', help='perfil_sim.json o perfil_real.json')
    ap.add_argument('--algoritmo', default='sac', choices=['sac'])
    ap.add_argument('--etiqueta', default='', help='p. ej. C4, o antes/después en la evaluación real')
    ap.add_argument('--configuracion', default='C4', choices=['C1', 'C2', 'C3', 'C4'])
    ap.add_argument('--semilla', type=int, default=0)
    ap.add_argument('--pasos', type=int, default=None, help='objetivo de pasos (por defecto, el del perfil)')
    ap.add_argument('--cada', type=int, default=None, help='pasos entre checkpoints')
    ap.add_argument('--reanudar', action='store_true', help='continúa el run desde su último checkpoint')
    ap.add_argument('--sobrescribir', action='store_true', help='empieza de cero un run que ya existe')
    ap.add_argument('--sin-parada', action='store_true', help='desactiva la parada temprana')
    ap.add_argument('--modelo', default=None, help='carpeta del run, .zip, o "aleatoria"')
    ap.add_argument('--episodios', type=int, default=None)
    ap.add_argument('--sin-pausa', action='store_true')
    ap.add_argument('--forzar', action='store_true', help='ejecuta aunque el perfil no sea compatible')
    ap.add_argument('--detalle', action='store_true', help='una línea por paso')
    a = ap.parse_args()

    if a.entrenar:
        sys.exit(modo_entrenar(a))
    elif a.evaluar:
        modo_evaluar(a)
    elif a.ejecutar:
        modo_evaluar(a, sin_fin=True)
    elif a.aleatorio:
        modo_aleatorio(a)
    elif a.comprobar:
        modo_comprobar(a)


if __name__ == '__main__':
    main()
