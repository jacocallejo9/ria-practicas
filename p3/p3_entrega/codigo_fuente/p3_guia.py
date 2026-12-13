#!/usr/bin/env python3
"""
Práctica 3 — Detección y redescripción del Robobo guía (sin ROS).

Fuente: el topic smartphone/detected_object (readDetectedObject), que da la
caja de UN objeto: x, y = centro en px desde la esquina superior izquierda,
width, height en px, confidence en [0,5, 1], label y timestamp.

Dos particularidades del puente (robobo_ros2, object_recognition_node.py)
que hay que tratar aquí:
  - Publica cada 0,2 s la ÚLTIMA detección conocida, aunque el guía haya
    salido de la imagen hace rato: no llega ningún mensaje de "no veo nada".
    Por eso una detección sólo cuenta como visible mientras se renueva: su
    timestamp cambia (caducidad_s). Si el detector no informa del timestamp
    (0), se mira la caja: si no cambia en caducidad_sin_timestamp_s
    mientras el robot se mueve, ya no es una imagen nueva.
  - Sólo publica si hay etiqueta: con varios objetos en la escena se filtra
    por 'etiquetas' y 'confianza_min'.

Redescripción (lo que recibe la política, igual en simulación y real):
  visible         1 / 0
  x               posición horizontal del centro de la caja, [-1, 1]
                  (> 0: guía a la derecha). Si no se ve, la última vista.
  distancia       tamaño aparente pasado a metros con d = k·t^(-p) (t =
                  alto, ancho o raíz del área de la caja en fracción de la
                  imagen), dividido por distancia_ref_m. Es el "tamaño
                  aparente" del enunciado expresado en una magnitud física:
                  k y p se calibran en cada mundo (--calibrar-guia) y la
                  observación significa lo mismo en los dos.
  vel_distancia   d(distancia)/dt entre lecturas visibles consecutivas, en
                  m/s / vel_distancia_ref_ms. Negativa si el guía frena o
                  se para (C4): es lo que permite anticipar las paradas.
  t_sin_guia      tiempo desde la última detección válida / t_sin_guia_ref_s.
"""

import math
import time


def corregir_alto(w, h, alto_min_rel=0.5):
    """Alto de la caja (px). Si es menor que alto_min_rel·ancho, la caja está
    aplastada (RoboboSim 4.4.1 lo hace a menudo: alto de 1-20 px con el ancho
    bien) y se toma el ancho: la carrocería del Robobo es casi cuadrada."""
    return float(w) if alto_min_rel > 0 and h < alto_min_rel * w else float(h)


class PercepcionGuia:

    def __init__(self, perfil):
        g = perfil['guia']
        n = perfil['politica']['normalizacion']
        self.etiquetas = set(g.get('etiquetas') or [])
        self.conf_min = float(g['confianza_min'])
        self.ancho_px, self.alto_px = [float(v) for v in g['resolucion_deteccion_px']]
        self.signo_x = 1.0 if g.get('signo_x', 1) >= 0 else -1.0
        self.modo_tamano = g.get('tamano', 'alto')
        self.k, self.p = float(g['distancia_k']), float(g['distancia_p'])
        self.caducidad = float(g['caducidad_s'])
        self.caducidad_sin_ts = float(g['caducidad_sin_timestamp_s'])
        self.tan_semi = math.tan(math.radians(g['fov_horizontal_deg']) / 2.0)
        self.d_ref = float(n['distancia_ref_m'])
        self.d_max_obs = float(n['distancia_max_obs'])
        self.vd_ref = float(n['vel_distancia_ref_ms'])
        self.t_ref = float(n['t_sin_guia_ref_s'])
        self.alto_min_rel = float(g.get('alto_min_rel', 0.5))
        # Las cajas pueden venir o no en el mismo espejo que la imagen:
        # guia.espejo_caja (si está) manda; si no, el de la cámara.
        self.espejo = bool(g.get('espejo_caja', perfil['camara'].get('espejo', False)))
        # Robot real (9-dic): entre las detecciones buenas llega a menudo una caja
        # fija con el centro en el borde inferior (x 240, y 640, 97x97 px, conf
        # 0,63) que no corresponde a nada de la imagen. Se descarta.
        self.descartar_borde_inferior = bool(g.get('descartar_borde_inferior', False))
        # Guía muy cerca (sólo robot real): ver _distancia_cerca y actualizar.
        c = g.get('cerca') or {}
        self.cerca = c if c.get('activo') else None
        self.descartadas = 0               # cajas fantasma descartadas
        self.baja_confianza = []           # confianzas de las detecciones rechazadas por confianza_min
        self.fuera_de_rango = 0            # detecciones con coordenadas fuera de la resolución
        self.reiniciar()

    def reiniciar(self, ahora=None):
        ahora = time.time() if ahora is None else ahora
        self._det = None                   # última detección aceptada: dict
        self._t_det = None                 # instante local en que cambió
        self._firma = None                 # timestamp o caja de la última
        self._invalida = None              # firma anterior al reinicio (no vale)
        self.x = 0.0
        self.d = self.d_ref                # sin verlo aún: "puede estar lejos"
        self.vd = 0.0
        self._ant = None                   # (t, d) de la lectura visible anterior
        self.t_visto = ahora
        self.n_nuevas = 0                  # detecciones nuevas recibidas

    def olvidar_actual(self):
        """La detección que hubiera antes de un reinicio no vale después."""
        self._invalida = self._firma

    # -----------------------------------------------------------------

    def recibir(self, x, y, w, h, conf, etiqueta, timestamp, ahora=None):
        """Mensaje de detected_object. Devuelve True si es una detección nueva del guía."""
        ahora = time.time() if ahora is None else ahora
        if self.etiquetas and etiqueta not in self.etiquetas:
            return False
        if conf < self.conf_min:
            self.baja_confianza.append(float(conf))   # para --diagnostico
            return False
        if w <= 0 or h <= 0:
            return False
        if self.descartar_borde_inferior and y >= self.alto_px - 1:
            self.descartadas += 1          # centro en el borde inferior: caja fantasma
            return False
        # RoboboSim 4.4.1 da a veces cajas aplastadas (alto de 1-20 px con el
        # ancho correcto). La carrocería es casi cuadrada: se toma el ancho.
        h = corregir_alto(w, h, self.alto_min_rel)
        if self.espejo:                  # misma imagen en espejo que en p3_robot
            x = self.ancho_px - x
        if x > self.ancho_px * 1.05 or y > self.alto_px * 1.05:
            self.fuera_de_rango += 1
        firma = ('ts', timestamp) if timestamp else ('caja', x, y, w, h)
        if firma == self._firma:
            return False
        self._firma = firma
        self._det = dict(x=x, y=y, w=w, h=h, conf=conf, etiqueta=etiqueta, ts=timestamp)
        self._t_det = ahora
        self.n_nuevas += 1
        return True

    def visible(self, ahora=None, robot_moviendose=True):
        ahora = time.time() if ahora is None else ahora
        if self._det is None or self._firma == self._invalida:
            return False
        edad = ahora - self._t_det
        if self._firma[0] == 'ts':
            return edad < self.caducidad
        # Sin timestamp: una caja idéntica con el robot en marcha es la misma imagen.
        return edad < (self.caducidad_sin_ts if robot_moviendose else 10 * self.caducidad_sin_ts)

    def caja_normalizada(self):
        """(cx, cy, ancho, alto) en fracción de la imagen de la última detección."""
        if self._det is None:
            return None
        d = self._det
        return (d['x'] / self.ancho_px, d['y'] / self.alto_px, d['w'] / self.ancho_px, d['h'] / self.alto_px)

    def tamano(self):
        _, _, w, h = self.caja_normalizada()
        if self.modo_tamano == 'ancho':
            return w
        if self.modo_tamano == 'area':
            return math.sqrt(w * h)
        return h

    def distancia_de_tamano(self, t):
        return self.k * max(t, 1e-4) ** (-self.p)

    def angulo(self, x_norm):
        """Ángulo (rad) del guía respecto al eje de la cámara; > 0 a la derecha."""
        return math.atan(x_norm * self.tan_semi)

    # -----------------------------------------------------------------

    def _distancia_cerca(self, d, w, borde_inf):
        """Robot real (11-dic): de cerca (< ~0,36 m con tilt 95) la caja toca el
        borde inferior de la imagen y el alto deja de crecer: la distancia se
        quedaba clavada en ~0,31 m aunque el guía estuviera casi tocando. Con la
        caja cortada abajo, el alto sólo da una cota superior: se usa también el
        ancho (que aún no está cortado) y se toma el menor."""
        c = self.cerca
        if borde_inf >= c['borde_inferior_frac'] and w > 0:
            d_ancho = float(c['k_ancho']) * max(w, 1e-4) ** (-float(c.get('p_ancho', 1.0)))
            if d_ancho < d:
                return d_ancho, True
        return d, False

    def actualizar(self, ahora=None, robot_moviendose=True, ir=None):
        """Redescripción en este instante. Devuelve un diccionario.

        ir: proximidad IR frontal [0, 1]; sólo se usa si el perfil tiene
        guia.cerca.activo (robot real)."""
        ahora = time.time() if ahora is None else ahora
        vis = self.visible(ahora, robot_moviendose)
        fuente = ''
        if vis:
            cx, cy, w, h = self.caja_normalizada()
            self.x = max(-1.0, min(1.0, self.signo_x * (2.0 * cx - 1.0)))
            t = self.tamano()
            d = self.distancia_de_tamano(t)
            if self.cerca:
                d, por_ancho = self._distancia_cerca(d, w, cy + h / 2.0)
                fuente = 'ancho' if por_ancho else ''
            if self._ant is not None and self._t_det > self._ant[0]:
                dt = max(self._t_det - self._ant[0], 1e-3)
                self.vd = (d - self._ant[1]) / dt
            if self._ant is None or self._t_det > self._ant[0]:
                self._ant = (self._t_det, d)
            self.d = d
            self.t_visto = self._t_det
        else:
            self._ant = None
            self.vd = 0.0
        t_sin = 0.0 if vis else ahora - self.t_visto

        # Guía delante pero demasiado cerca para el detector (robot real, 11-dic):
        # al acercarse al guía parado el detector deja de verlo, t_sin_guia crece
        # y la política (que en sim sólo perdía al guía cuando se alejaba)
        # acelera y choca. Si el IR frontal ve algo cerca, o el guía se perdió
        # hace poco estando cerca, se sigue presentando a la política como visible,
        # delante, a la última distancia (o a d_ir_m si el IR lo ve más cerca).
        obs_vis, obs_d, obs_vd, obs_t_sin = float(vis), self.d, self.vd, t_sin
        if self.cerca:
            c = self.cerca
            ir_cerca = ir is not None and ir >= float(c['ir_umbral'])
            if ir_cerca:
                obs_d = min(obs_d, float(c['d_ir_m']))
                if not vis:
                    obs_vis, obs_vd, obs_t_sin = 1.0, 0.0, 0.0
                    fuente = 'cerca_ir'
                elif obs_d < self.d:
                    fuente = 'ir'
            elif (not vis and self.d <= float(c['d_memoria_m'])
                  and t_sin <= float(c['memoria_s'])):
                obs_vis, obs_vd, obs_t_sin = 1.0, 0.0, 0.0
                fuente = 'cerca_memoria'
        etiqueta = self._det['etiqueta'] if self._det else ''
        if fuente:
            etiqueta = '{}+{}'.format(etiqueta, fuente) if etiqueta else fuente
        return {
            'visible': vis,
            'x': self.x,
            'd': obs_d,
            'vd': obs_vd,
            't_sin': t_sin,
            'tamano': self.tamano() if self._det is not None else 0.0,
            'conf': self._det['conf'] if self._det else 0.0,
            'etiqueta': etiqueta,
            'fuente': fuente,
            'caja': self.caja_normalizada() if vis else None,
            # Normalizadas para la observación
            'obs_visible': obs_vis,
            'obs_x': self.x,
            'obs_distancia': max(0.0, min(obs_d / self.d_ref, self.d_max_obs)),
            'obs_vel_distancia': max(-1.0, min(obs_vd / self.vd_ref, 1.0)),
            'obs_t_sin': min(obs_t_sin / self.t_ref, 1.0),
        }
