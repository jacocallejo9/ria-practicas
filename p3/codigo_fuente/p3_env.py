#!/usr/bin/env python3
"""
Práctica 3 — Entorno Gymnasium del seguidor en RoboboCity.

El mismo código en simulación y en el robot real: lo que cambia es el
perfil (perfil_sim.json / perfil_real.json).

--------------------------------------------------------------------
QUÉ HACE CADA PASO (step)
--------------------------------------------------------------------
  1. Acción normalizada [-1, 1]^2 (o ^3 con pan) -> v (m/s) y w (rad/s)
     reales -> cmd_vel dividiendo por factor_v y factor_w del perfil
     (calibración de motores).
  2. Si hay PARADA OPERATIVA (seguridad del perfil: carril perdido más de
     tiempo_max_sin_carril_s, sin imágenes, IR), se manda v = w = 0 por
     encima de la política y se registra.
  3. La orden se mantiene periodo_control_s y después se espera una imagen
     llegada DESPUÉS de ese periodo: la observación es posterior a la acción.
  4. Observación (p3_observacion.py): guía (detected_object) + carril
     (image_raw con p3_carril.py) + IR + acción anterior (+ pan).
  5. Sólo en simulación: verdad del terreno (p3_simulador.py) para la
     recompensa, la terminación y las métricas. Nunca entra en la observación.

--------------------------------------------------------------------
MODOS
--------------------------------------------------------------------
  'entrenamiento'  termina por guía perdido, contacto, salida de la calzada
                   y adelantamiento (terminacion_entrenamiento del perfil);
                   reinicio mixto; aleatorización de dominio activa.
  'evaluacion'     protocolo: reinicio de escena, sin aleatorización; el
                   contacto NO termina (se cuenta); termina por
                   intervención (guía perdido, fuera de la calzada,
                   adelantamiento, atasco) o al completar el recorrido.
  'ejecucion'      como evaluación pero sin límite de tiempo.
  En el robot real no hay verdad del terreno: ni recompensa ni
  terminación automática; el operador anota los eventos (p3_entrenar.py).

Cada paso devuelve en info['fila'] todo lo que pide el registro del
enunciado (p3_registro.py lo escribe).
"""

import math
import time
from collections import deque

import numpy as np

import gymnasium as gym
from gymnasium import spaces

from p3_comun import es_simulacion, LineaCentral, ConvencionRumbo, angulo_hacia, envolver
from p3_carril import DetectorCarril
from p3_guia import PercepcionGuia
import p3_observacion

MODOS = ('entrenamiento', 'evaluacion', 'ejecucion')

AVISO_CONGELADO = (
    '*** El robot no se mueve aunque se le manda girar. Causas posibles:\n'
    '    1. La ventana de RoboboSim no está en primer plano (sin foco congela la física).\n'
    '    2. Se ha cerrado/reabierto RoboboSim o recargado el mundo: reinicia el puente.\n'
    '    3. El salvapantallas o la suspensión de Windows (ver README: entrenamientos largos).\n'
    '    Esperando... ***')


class SeguidorEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, perfil, modo='entrenamiento', configuracion='C4', pasos_max=None,
                 verbose=False, aleatorizar=None):
        super().__init__()
        if modo not in MODOS:
            raise ValueError('modo desconocido: ' + str(modo))
        self.perfil = perfil
        self.modo = modo
        self.configuracion = configuracion
        self.verbose = verbose
        self.sim_activo = es_simulacion(perfil)
        acc = perfil['politica']['accion']
        self.v_min, self.v_max, self.w_max = acc['v_min_ms'], acc['v_max_ms'], acc['w_max_rads']
        self.factor_v, self.factor_w = acc['factor_v'], acc['factor_w']
        self.pan = acc['pan']
        self.seg = perfil['seguridad']
        self.n_accion = 3 if self.pan['activo'] else 2

        if self.sim_activo:
            s = perfil['simulador']
            self.p = s['protocolo']
            ent = s['entrenamiento']
            self.pasos_max = pasos_max or (ent['pasos_max_episodio'] if modo == 'entrenamiento' else 10 ** 9)
            al = s.get('aleatorizacion', {})
            self.aleat = al if (al.get('activa') and (aleatorizar if aleatorizar is not None
                                                      else modo == 'entrenamiento')) else None
        else:
            self.p = None
            self.pasos_max = pasos_max or 10 ** 9
            self.aleat = None

        # -------------------------------------------------- percepción y robot
        self.guia = PercepcionGuia(perfil)
        self.carril = DetectorCarril(perfil)
        from p3_robot import InterfazRobot
        self.robot = InterfazRobot(perfil, self.guia)

        # -------------------------------------------------- simulador
        self.sim = self.linea = self.recompensa = None
        self.rumbo = None
        if self.sim_activo:
            import os
            from p3_simulador import ClienteSim
            from p3_recompensa import Recompensa
            s = perfil['simulador']
            self.sim = ClienteSim(perfil)
            self.recompensa = Recompensa(perfil)
            self.rumbo = ConvencionRumbo(s['rumbo']['signo'], s['rumbo']['offset_deg'])
            ruta = s.get('archivo_linea_central', '')
            if ruta and os.path.exists(ruta):
                self.linea = LineaCentral(np.load(ruta))
            elif ruta:          # '' = sin línea a propósito (--grabar-linea)
                print('AVISO: no existe la línea central "{}": sin carril real, sin colocación y '
                      'sin vueltas. Grábala con  python3 p3_herramientas.py --grabar-linea'.format(ruta))

        # -------------------------------------------------- espacios
        bajo, alto = p3_observacion.limites_observacion(perfil)
        self.nombres_obs = p3_observacion.nombres_observacion(perfil)
        self.observation_space = spaces.Box(bajo, alto, dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.n_accion,), dtype=np.float32)

        self.episodio = 0
        self._firma, self._t_cambio = None, time.time()
        self._hist_guia = deque(maxlen=50)
        self._reiniciar_estado()

        # -------------------------------------------------- arranque
        self.robot.iniciar_reconocimiento()
        if not self.robot.esperar_imagen_nueva(0.0, 10.0):
            raise RuntimeError('No llegan imágenes de smartphone/camera/image_raw. ¿Está el puente '
                               'lanzado con modules:="[\'camera\',\'object_recognition\']"?')
        self.colocar_atril()

    # =================================================================
    # Estado
    # =================================================================

    def _reiniciar_estado(self):
        ahora = time.time()
        self.pasos = 0
        self.t_inicio = ahora
        self.ultima_accion = np.zeros(self.n_accion, np.float32)
        self.guia.reiniciar(ahora)
        self.carril.reiniciar()
        self._carril = {'valido': 0.0, 'desplazamiento': 0.0, 'angulo': 0.0, 'curvatura': 0.0}
        self._t_img_procesada = 0.0
        self.t_carril_visto = ahora
        self.parada = ''
        self.pan_actual = float(self.perfil['camara'].get('pan_deg') or 0.0)
        self._ant = None                    # (d, e) para el moldeado
        self._s_ant = None
        self.progreso = 0.0                 # m recorridos sobre la línea central
        self.t_contacto = None
        self.tipo_reinicio = ''
        # Aleatorización por episodio
        a = self.aleat
        r = self.np_random                  # Gymnasium lo crea (y siembra) si hace falta
        self.esc_d = r.uniform(*a['escala_distancia']) if a else 1.0
        self.esc_v = r.uniform(*a['escala_v']) if a else 1.0
        self.esc_w = r.uniform(*a['escala_w']) if a else 1.0

    # =================================================================
    # Actuación
    # =================================================================

    def accion_a_velocidades(self, a):
        v = self.v_min + (float(a[0]) + 1.0) * 0.5 * (self.v_max - self.v_min)
        w = float(a[1]) * self.w_max
        pan = float(a[2]) * self.pan['max_deg'] if self.n_accion == 3 else None
        return v, w, pan

    def velocidades_a_accion(self, v, w):
        a = [2.0 * (v - self.v_min) / (self.v_max - self.v_min) - 1.0, w / self.w_max]
        if self.n_accion == 3:
            a.append(self.pan_actual / self.pan['max_deg'])
        return np.clip(np.array(a, np.float32), -1, 1)

    def orden_cmd(self, v, w):
        """Velocidades reales -> cmd_vel (calibración de motores y, en
        entrenamiento, el factor aleatorio de la aleatorización de dominio)."""
        return v / self.factor_v * self.esc_v, w / self.factor_w * self.esc_w

    def colocar_atril(self):
        cam = self.perfil['camara']
        self.robot.colocar_tilt(cam.get('tilt_deg'))
        if cam.get('pan_deg') is not None:
            self.robot.colocar_pan(cam['pan_deg'], esperar=True)
            self.pan_actual = float(cam['pan_deg'])

    # =================================================================
    # Percepción
    # =================================================================

    def _percibir(self):
        ahora = time.time()
        rng = self.np_random
        ir = self.robot.ir_frontal()
        guia = self.guia.actualizar(ahora, self.robot.moviendose(), ir)
        if self.aleat:
            a = self.aleat
            guia = dict(guia)
            if guia['visible']:
                guia['obs_x'] = float(np.clip(guia['obs_x'] + rng.normal(0, a['ruido_x']), -1, 1))
                guia['obs_distancia'] = float(np.clip(guia['obs_distancia'] * self.esc_d, 0,
                                                      self.observation_space.high[2]))
                if rng.random() < a['prob_perder_guia']:
                    guia['obs_visible'] = 0.0

        img, edad = self.robot.imagen()
        nueva = self.robot.t_imagen > self._t_img_procesada
        if img is not None and edad <= self.perfil['camara']['antiguedad_max_s']:
            if nueva:
                self._t_img_procesada = self.robot.t_imagen
                res = self.carril.detectar(img, guia['caja'])
                self._carril = {k: res[k] for k in ('valido', 'desplazamiento', 'angulo', 'curvatura')}
        else:
            self._carril = dict(self._carril, valido=0.0)
        carril = dict(self._carril)
        if self.aleat and carril['valido'] > 0:
            a = self.aleat
            carril['desplazamiento'] = float(np.clip(carril['desplazamiento'] + rng.normal(0, a['ruido_carril_desplazamiento']), -1, 1))
            carril['angulo'] = float(np.clip(carril['angulo'] + rng.normal(0, a['ruido_carril_angulo']), -1, 1))
            if rng.random() < a['prob_perder_carril']:
                carril['valido'] = 0.0
        if carril['valido'] >= self.seg.get('umbral_validez_carril', 0.3):
            self.t_carril_visto = ahora
        t_sin_carril = ahora - self.t_carril_visto
        obs =p3_observacion.construir(self.perfil, guia, carril, t_sin_carril, ir,
                                       self.ultima_accion, self.pan_actual)
        perc = {'guia': guia, 'carril': carril, 't_sin_carril': t_sin_carril, 'ir': ir,
                'edad_imagen': edad, 't': ahora}
        return obs, perc

    def _parada_operativa(self, perc):
        """Motivo de parada operativa ('' si no hay)."""
        s = self.seg
        if perc['edad_imagen'] > s['tiempo_max_sin_imagen_s']:
            return 'sin_imagen'
        if s.get('ir_parada', 0) and perc['ir'] >= s['ir_parada']:
            return 'ir'
        sin_carril = perc['t_sin_carril'] > s['tiempo_max_sin_carril_s']
        if s['parada'] == 'sin_carril' and sin_carril:
            return 'sin_carril'
        if s['parada'] == 'sin_carril_y_sin_guia' and sin_carril and not perc['guia']['visible']:
            return 'sin_carril_ni_guia'
        return ''

    def _freno_distancia(self, v, perc):
        """Capa de seguridad operativa, NO aprendida (perfil seguridad.freno_distancia).

        Limita la velocidad de avance según la distancia estimada al guía: sin
        límite a d_frenar_m o más, límite lineal hasta 0 en d_parar_m. Usa la
        distancia que ve la política (incluye 'cerca_ir' y 'cerca_memoria').
        Devuelve (v limitada, motivo): motivo 'freno' si recorta, 'distancia'
        si para, '' si no actúa. Sin la sección en el perfil no hace nada.
        """
        f = self.seg.get('freno_distancia')
        if not f or not f.get('activo') or perc is None or v <= 0:
            return v, ''
        g = perc['guia']
        if not (g['visible'] or g['obs_visible'] > 0):
            return v, ''
        d0, d1 = float(f['d_parar_m']), float(f['d_frenar_m'])
        lim = self.v_max * min(max((g['d'] - d0) / (d1 - d0), 0.0), 1.0)
        if v <= lim:
            return v, ''
        return lim, ('distancia' if lim <= 0 else 'freno')

    # =================================================================
    # Verdad del terreno (sólo simulación)
    # =================================================================

    def _medidas(self):
        c = self.perfil['simulador']['carril_real']
        sx, sz, syaw, _ = self.sim.seguidor()
        g, _ = self.sim.guia()
        ahora = time.time()
        firma = np.array([sx, sz, syaw, g[0], g[1]])
        if self._firma is None or np.max(np.abs(firma - self._firma)) > 1e-5:
            self._t_cambio = ahora
        self._firma = firma
        self._hist_guia.append((ahora, g[0], g[1]))
        # Velocidad del guía: entre sus dos últimas posiciones RECIBIDAS (RoboboSim
        # manda la de los objetos una vez por segundo: ver p3_simulador.py).
        v_guia = self.sim.velocidad_guia()
        f = np.array([sx, sz])
        sep = float(np.linalg.norm(g - f))
        m = {'separacion': sep, 'pos_seguidor': f, 'pos_guia': g, 'yaw': syaw,
             'desviacion_deg': math.degrees(envolver(angulo_hacia(f, g) - self.rumbo(syaw))),
             'v_guia': v_guia, 'error_lateral': float('nan'), 'en_carril': None,
             'en_calzada': True, 'adelanta': False, 'contacto': sep < self.p['contacto_m']}
        if self.linea is not None:
            s_g, _ = self.linea.proyectar(g)
            s_f, e = self.linea.proyectar(f)
            if self._s_ant is not None:
                self.progreso += self.linea.avance(self._s_ant, s_f)
            self._s_ant = s_f
            m.update(error_lateral=e,
                     en_carril=abs(e) <= c['ancho_carril_m'] / 2.0,
                     en_calzada=-c['calzada_exterior_m'] <= e <= c['calzada_interior_m'],
                     adelanta=self.linea.separacion(s_g, s_f) < 0)
        m['progreso'] = self.progreso
        return m

    def congelado(self):
        return self.robot.moviendose() and \
            time.time() - self._t_cambio > self.perfil['simulador']['congelado_s']

    def esperar_simulador_activo(self):
        """Bloquea hasta comprobar que la física avanza (giro corto a un lado y vuelta)."""
        avisado = False
        while True:
            yaw0 = self.sim.seguidor()[2]
            self.robot.publicar(0.0, 0.3)
            t0, movido = time.time(), None
            while time.time() - t0 < 1.0:
                self.robot.esperar(0.03)
                if abs(math.degrees(envolver(math.radians(self.sim.seguidor()[2] - yaw0)))) > 0.3:
                    movido = time.time() - t0
                    break
            if movido is not None:
                self.robot.publicar(0.0, -0.3)
                self.robot.esperar(movido)
                self.robot.detener()
                if avisado:
                    print('*** El simulador vuelve a correr. ***')
                self._t_cambio = time.time()
                return
            self.robot.detener()
            if not avisado:
                print(AVISO_CONGELADO)
                avisado = True
            self.robot.esperar(0.5)

    def colocar_seguidor_detras(self, distancia, lateral=0.0, giro_deg=0.0):
        """Coloca al seguidor 'distancia' m por detrás del guía, sobre la línea
        central (desplazado 'lateral' m y girado 'giro_deg' respecto a la
        tangente) o, sin línea, en la recta seguidor-guía."""
        g, _ = self.sim.guia()
        if self.linea is not None:
            s_g, _ = self.linea.proyectar(g)
            punto, tang = self.linea.punto(s_g - distancia)
            normal = np.array([tang[1], -tang[0]])
            punto = punto + normal * lateral
            rumbo = math.atan2(tang[0], tang[1])
        else:
            f = np.array(self.sim.seguidor()[:2])
            u = (g - f) / max(np.linalg.norm(g - f), 1e-6)
            punto = g - distancia * u
            rumbo = math.atan2(u[0], u[1])
        rumbo += math.radians(giro_deg)
        self.robot.detener()
        for _ in range(2):
            self.sim.colocar_seguidor(punto[0], punto[1], self.rumbo.a_yaw(rumbo))
            t0 = time.time()
            while time.time() - t0 < 1.0:
                self.robot.esperar(0.05)
                if np.linalg.norm(np.array(self.sim.seguidor()[:2]) - punto) < 0.03:
                    self.robot.esperar(0.1)
                    return punto, rumbo
        print('AVISO: no se ha podido comprobar la colocación del seguidor.')
        return punto, rumbo

    def _arranque(self):
        """Tras reiniciar la escena: avanzar recto hasta acercarse al guía
        (por si el guía espera a que el seguidor se acerque, como en Follow City)."""
        r = self.perfil['simulador']['reinicio']['arranque']
        if not r.get('activo'):
            return
        v = r['v_ms']
        self.robot.publicar(*self.orden_cmd(v, 0.0))
        t0 = time.time()
        while time.time() - t0 < r['t_max_s']:
            self.robot.esperar(0.05)
            g = self.guia.actualizar(time.time(), True)
            if g['visible'] and g['d'] <= r['distancia_m']:
                break
        self.ultima_accion = self.velocidades_a_accion(v, 0.0)

    # =================================================================
    # Gymnasium
    # =================================================================

    def _elegir_reinicio(self):
        if not self.sim_activo:
            return 'manual'
        if self.modo != 'entrenamiento' or self.linea is None:
            return 'escena'
        r = self.perfil['simulador']['reinicio']
        if r['entrenamiento'] == 'mixto':
            return 'escena' if self.np_random.random() < r['prob_escena'] else 'colocar'
        return r['entrenamiento']

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.robot.detener()
        tipo = (options or {}).get('reinicio') or self._elegir_reinicio()
        if tipo == 'escena':
            self.sim.reiniciar()
            self.robot.esperar(self.perfil['simulador']['espera_reset_s'])
            self.esperar_simulador_activo()
            self.colocar_atril()
        elif tipo == 'colocar':
            self.esperar_simulador_activo()
            r = self.perfil['simulador']['reinicio']
            self.colocar_seguidor_detras(self.np_random.uniform(*r['separacion_colocar_m']),
                                         self.np_random.uniform(-1, 1) * r['ruido_lateral_m'],
                                         self.np_random.uniform(-1, 1) * r['ruido_rumbo_deg'])
        elif tipo == 'manual':
            input('\n[reset] Coloca el seguidor detrás del guía, en su carril, y pulsa Enter... ')
            self.colocar_atril()
        # 'ninguno': se sigue desde donde está (ejecución continua)

        self._reiniciar_estado()
        self.episodio += 1
        self.tipo_reinicio = tipo
        self.guia.olvidar_actual()
        self._hist_guia.clear()
        t = time.time()
        self.robot.esperar_imagen_nueva(t, 2.0)
        t0 = time.time()
        while not self.guia.visible(time.time(), False) and time.time() - t0 < 2.0:
            self.robot.esperar(0.05)
        if tipo == 'escena':
            self._arranque()
        self.t_inicio = time.time()
        self.guia.t_visto = self.t_inicio
        self.t_carril_visto = self.t_inicio
        obs, perc = self._percibir()
        self._perc_ult = perc
        self.parada = self._parada_operativa(perc)
        info = {'reinicio': tipo}
        if self.sim_activo:
            m = self._medidas()
            self._ant = (m['separacion'], m['error_lateral'])
            self._t_cambio = time.time()
        return obs, info

    def step(self, accion):
        a = np.clip(np.asarray(accion, dtype=np.float32).reshape(self.n_accion), -1.0, 1.0)
        v, w, pan = self.accion_a_velocidades(a)
        v_apl, w_apl = (0.0, 0.0) if self.parada else (v, w)
        freno = ''
        if not self.parada:
            v_apl, freno = self._freno_distancia(v_apl, getattr(self, '_perc_ult', None))
        v_cmd, w_cmd = self.orden_cmd(v_apl, w_apl)

        # 1-3. Aplicar, mantener periodo_control_s y esperar una imagen posterior
        self.robot.publicar(v_cmd, w_cmd)
        if pan is not None and abs(pan - self.pan_actual) >= self.pan['umbral_cambio_deg']:
            self.robot.colocar_pan(pan, self.pan['velocidad'], esperar=False)
            self.pan_actual = pan
        self.robot.esperar(self.seg['periodo_control_s'])
        self.robot.esperar_imagen_nueva(time.time(), self.seg['espera_imagen_max_s'])

        # 4. Observación
        self.pasos += 1
        self.ultima_accion = a
        parada_aplicada = self.parada or freno
        obs, perc = self._percibir()
        self._perc_ult = perc
        self.parada = self._parada_operativa(perc)
        t_ep = time.time() - self.t_inicio

        fila = self._fila(obs, perc, a, v, w, v_cmd, w_cmd, parada_aplicada, t_ep)
        info = {'fila': fila, 'causa': '', 't': t_ep, 'v': v, 'w': w,
                'visible': perc['guia']['visible'], 'carril_valido': perc['carril']['valido']}
        terminated = truncated = False
        r = 0.0

        # 5. Verdad del terreno, recompensa y terminación (simulación)
        if self.sim_activo:
            m = self._medidas()
            if self.congelado():
                info['causa'] = 'congelado'
                truncated = True
                self.esperar_simulador_activo()
            else:
                causa = self._causa_fin(m, perc, t_ep)
                fallo = causa not in ('', 'completado', 'tiempo')
                terminated = fallo
                truncated = causa in ('completado', 'tiempo')
                g = perc['guia']
                theta = self.guia.angulo(g['x']) if g['visible'] else None
                r, desglose = self.recompensa(self._ant, m['separacion'], m['error_lateral'], theta,
                                              g['visible'], m['contacto'], fallo)
                self._ant = (m['separacion'], m['error_lateral'])
                info['causa'] = causa
                fila.update(desglose)
            fila.update(self._fila_sim(m))
            fila['r'] = r
        if not terminated and not truncated and self.pasos >= self.pasos_max:
            truncated = True
            info['causa'] = 'tiempo'
        fila['causa'] = info['causa']
        if terminated or truncated:
            self.robot.detener()

        if self.verbose:
            g = perc['guia']
            print('p{:4d} t{:6.1f} vis{:d} x{:+.2f} d^{:.2f} | car{:.2f} des{:+.2f} ang{:+.2f} | '
                  'v{:.2f} w{:+.2f} {} | sep {} e {} r{:+.2f} {}'.format(
                      self.pasos, t_ep, int(g['visible']), g['x'], g['d'], perc['carril']['valido'],
                      perc['carril']['desplazamiento'], perc['carril']['angulo'], v, w,
                      ('PARADA:' + parada_aplicada) if parada_aplicada else '',
                      '{:.2f}'.format(fila.get('separacion_m', float('nan'))),
                      '{:+.3f}'.format(fila.get('error_lateral_m', float('nan'))), r, info['causa']))
        return obs, r, terminated, truncated, info

    def _causa_fin(self, m, perc, t_ep):
        p = self.p
        if m['separacion'] > p['perdido_m'] or perc['guia']['t_sin'] > p['t_sin_guia_s']:
            return 'guia_perdido'
        if not m['en_calzada']:
            return 'fuera_calzada'
        if m['adelanta']:
            return 'adelanta'
        if self.modo == 'entrenamiento':
            t = self.perfil['simulador']['terminacion_entrenamiento']
            if t['contacto'] and m['contacto']:
                return 'contacto'
            if t['fuera_carril'] and m['en_carril'] is False:
                return 'fuera_carril'
            return ''
        # evaluación / ejecución: el contacto se cuenta; sólo el atasco es intervención
        if m['contacto']:
            self.t_contacto = self.t_contacto or time.time()
            if time.time() - self.t_contacto > p['atasco_s']:
                return 'atasco'
        else:
            self.t_contacto = None
        if self.modo == 'evaluacion':
            if self.linea is not None and self.progreso >= p['vueltas'] * self.linea.L:
                return 'completado'
            if t_ep >= p['duracion_max_s']:
                return 'tiempo'
        return ''

    # =================================================================
    # Registro
    # =================================================================

    def _fila(self, obs, perc, a, v, w, v_cmd, w_cmd, parada, t_ep):
        g, c = perc['guia'], perc['carril']
        caja = g['caja'] or (float('nan'),) * 4
        fila = {
            't_unix': perc['t'], 't_s': t_ep, 'entorno': self.perfil.get('entorno'),
            'configuracion': self.configuracion, 'modo': self.modo, 'episodio': self.episodio,
            'paso': self.pasos, 'reinicio': self.tipo_reinicio,
            'guia_visible': int(g['visible']), 'guia_x': g['x'], 'guia_d_est_m': g['d'],
            'guia_vd_est_ms': g['vd'], 'guia_t_sin_s': g['t_sin'], 'guia_tamano': g['tamano'],
            'guia_conf': g['conf'], 'guia_etiqueta': g['etiqueta'],
            'caja_cx': caja[0], 'caja_cy': caja[1], 'caja_w': caja[2], 'caja_h': caja[3],
            'carril_valido': c['valido'], 'carril_desplazamiento': c['desplazamiento'],
            'carril_angulo': c['angulo'], 'carril_curvatura': c['curvatura'],
            'carril_t_sin_s': perc['t_sin_carril'], 'imagen_edad_s': perc['edad_imagen'],
            'ir_frontal': perc['ir'], 'pan_deg': self.pan_actual,
            'v_ms': v, 'w_rads': w, 'v_cmd': v_cmd, 'w_cmd': w_cmd,
            'parada_operativa': parada,
        }
        for i, n in enumerate(self.nombres_obs):
            fila['obs_' + n] = float(obs[i])
        for i in range(self.n_accion):
            fila['accion_{}'.format(i)] = float(a[i])
        return fila

    def _fila_sim(self, m):
        return {
            'separacion_m': m['separacion'], 'error_lateral_m': m['error_lateral'],
            'en_carril': '' if m['en_carril'] is None else int(m['en_carril']),
            'en_calzada': int(m['en_calzada']), 'contacto': int(m['contacto']),
            'adelanta': int(m['adelanta']), 'desviacion_deg': m['desviacion_deg'],
            'v_guia_ms': m['v_guia'], 'progreso_m': m['progreso'],
            'seg_x_m': float(m['pos_seguidor'][0]), 'seg_z_m': float(m['pos_seguidor'][1]),
            'guia_x_m': float(m['pos_guia'][0]), 'guia_z_m': float(m['pos_guia'][1]),
        }

    def close(self):
        try:
            self.robot.cerrar()
        except Exception:
            pass
        try:
            if self.sim is not None:
                self.sim.cerrar()
        except Exception:
            pass
