#!/usr/bin/env python3
"""
Práctica 3 — Canal privilegiado con RoboboSim (sólo simulación).

Lo que es del ROBOT (cámara, detector de objetos, IR, cmd_vel, pan/tilt)
pasa por ROS 2 (p3_robot.py). Lo que sólo existe en el simulador
(posiciones reales, reinicio de la escena y colocación del seguidor) se
pide aquí con una conexión DIRECTA (librería robobosim, puerto 50505),
igual que en la P1: pedir el reinicio a través del puente le cierra la
conexión, y reenviar por ROS 2 las posiciones de todos los objetos lo
satura. Nada de esto entra en la observación de la política.

En RoboboCity el guía puede ser otro robot de la escena o un objeto: el
perfil lo indica en simulador.guia = {'tipo': 'robot'|'objeto', 'id': ...}.
python3 p3_herramientas.py --diagnostico  lista robots y objetos.

Frecuencia: RoboboSim 4.4.1 envía la posición de los OBJETOS (el guía de
RoboboCity es el objeto PATHFOLLOWROBOBO) una vez por segundo, y la de los
robots cada ~0,2 s (medido con --diagnostico). Por eso un hilo anota el
instante en que llega cada posición del guía, y guia() la extrapola con la
velocidad entre las dos últimas (como mucho simulador.extrapolar_guia_max_s).
velocidad_guia() da esa velocidad (para detectar las paradas del guía).

Unidades devueltas: metros y grados.
"""

import contextlib
import io
import threading
import time
from collections import deque

import numpy as np

try:
    from robobosim.RoboboSim import RoboboSim
    from robobosim.utils.ConnectionState import ConnectionState
    HAY_ROBOBOSIM = True
except ImportError:
    RoboboSim = ConnectionState = None
    HAY_ROBOBOSIM = False


class ClienteSim:

    def __init__(self, perfil, comprobar_guia=True):
        if not HAY_ROBOBOSIM:
            raise RuntimeError('Falta la librería robobosim:  pip install --user robobosim')
        s = perfil['simulador']
        self.ip = s['ip']
        self.robot_id = int(s['robot_seguidor'])
        self.guia_tipo = s['guia']['tipo']
        self.guia_id = s['guia']['id']
        self.extrapolar_max = float(s.get('extrapolar_guia_max_s', 1.2))
        self.sim = None
        # Llegadas de la posición del guía: (instante local, array([x, z]) m)
        self._llegadas = deque(maxlen=8)
        self._ult_loc = None
        self._cerrojo = threading.Lock()
        self._vigilar = True
        threading.Thread(target=self._vigilar_guia, daemon=True).start()
        self.conectar(comprobar_guia)

    # -----------------------------------------------------------------

    def conectar(self, comprobar_guia=True):
        self.cerrar()
        self.olvidar_guia()
        self.sim = RoboboSim(self.ip)
        with contextlib.redirect_stdout(io.StringIO()):
            self.sim.connect()
        t0 = time.time()
        while time.time() - t0 < 5.0:
            if self.sim.getRobotLocation(self.robot_id) and \
                    (not comprobar_guia or self._loc_guia()):
                return
            time.sleep(0.05)
        raise RuntimeError(
            'RoboboSim no envía la posición del seguidor ({}) o del guía ({} {}). ¿Está abierto '
            'el mundo? Revisa simulador.guia en el perfil con  p3_herramientas.py --diagnostico'
            .format(self.robot_id, self.guia_tipo, self.guia_id))

    def conectado(self):
        return self.sim is not None and self.sim.rem.connectionState == ConnectionState.CONNECTED

    def asegurar(self):
        if not self.conectado():
            print('[sim] conexión con RoboboSim perdida: reconectando...')
            self.conectar()

    def cerrar(self):
        if self.sim is not None:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.sim.disconnect()
            except Exception:
                pass
        self.sim = None

    # -----------------------------------------------------------------

    def listar(self):
        """(robots, objetos) de la escena, tal como los da el simulador."""
        self.asegurar()
        return self.sim.getRobots(), self.sim.getObjects()

    def _loc_guia(self):
        if self.guia_tipo == 'robot':
            return self.sim.getRobotLocation(int(self.guia_id))
        return self.sim.getObjectLocation(self.guia_id)

    def seguidor(self):
        """(x m, z m, rotación y en grados, altura y en mm) del seguidor."""
        self.asegurar()
        loc = self.sim.getRobotLocation(self.robot_id)
        p, r = loc['position'], loc['rotation']
        return p['x'] / 1000.0, p['z'] / 1000.0, r['y'], p['y']

    def _vigilar_guia(self):
        """Anota cuándo llega cada posición nueva del guía. La librería sustituye
        el diccionario en cada mensaje, así que basta comparar la identidad
        (detecta también los mensajes con el guía parado)."""
        while self._vigilar:
            time.sleep(0.01)
            try:
                loc = self._loc_guia() if self.sim is not None else None
            except Exception:
                loc = None
            if loc is None or loc is self._ult_loc:
                continue
            self._ult_loc = loc
            pos = np.array([loc['position']['x'], loc['position']['z']]) / 1000.0
            with self._cerrojo:
                self._llegadas.append((time.time(), pos))

    def _velocidad(self):
        """Vector velocidad (m/s) entre las dos últimas llegadas, o None."""
        with self._cerrojo:
            if len(self._llegadas) < 2:
                return None
            (t0, p0), (t1, p1) = self._llegadas[-2], self._llegadas[-1]
        if not 0.05 < t1 - t0 < 3.0:
            return None
        v = (p1 - p0) / (t1 - t0)
        return v if np.linalg.norm(v) < 1.0 else None     # salto (reinicio): no es velocidad

    def velocidad_guia(self):
        """Rapidez del guía (m/s) entre sus dos últimas posiciones, o nan."""
        v = self._velocidad()
        return float('nan') if v is None else float(np.linalg.norm(v))

    def guia(self, extrapolar=True):
        """(posición (x, z) en m, rotación y en grados o None si es un objeto).
        Con extrapolar, la última posición recibida avanzada con su velocidad
        el tiempo transcurrido desde que llegó (como mucho extrapolar_max)."""
        self.asegurar()
        loc = self._loc_guia()
        if loc is None:
            raise RuntimeError('El simulador no da la posición del guía ({} {}).'.format(
                self.guia_tipo, self.guia_id))
        pos = np.array([loc['position']['x'], loc['position']['z']]) / 1000.0
        rot = loc.get('rotation', {}).get('y') if self.guia_tipo == 'robot' else None
        if extrapolar and self.extrapolar_max > 0:
            with self._cerrojo:
                ult = self._llegadas[-1] if self._llegadas else None
            v = self._velocidad()
            if ult is not None and v is not None and np.allclose(ult[1], pos):
                pos = pos + v * min(time.time() - ult[0], self.extrapolar_max)
        return pos, rot

    def llegadas_guia(self):
        """Copia de las últimas llegadas [(t, array([x, z]))]."""
        with self._cerrojo:
            return list(self._llegadas)

    def olvidar_guia(self):
        """Tras reiniciar la escena o mover objetos: la velocidad anterior no vale."""
        with self._cerrojo:
            self._llegadas.clear()

    # -----------------------------------------------------------------

    def reiniciar(self):
        self.asegurar()
        self.sim.resetSimulation()
        self.olvidar_guia()
        time.sleep(0.3)
        if not self.conectado():
            self.conectar()
        self.esperar_guia_nuevo(time.time() + 0.1)

    def esperar_guia_nuevo(self, desde, t_max=2.5):
        """Espera a una posición del guía que llegue después de 'desde'
        (tras un reinicio, la anterior puede durar hasta 1 s)."""
        t0 = time.time()
        while time.time() - t0 < t_max:
            with self._cerrojo:
                if self._llegadas and self._llegadas[-1][0] > desde:
                    return True
            time.sleep(0.02)
        return False

    def colocar_seguidor(self, x, z, yaw_deg, altura_mm=None):
        self.asegurar()
        if altura_mm is None:
            altura_mm = self.seguidor()[3]
        self.sim.setRobotLocation(self.robot_id,
                                  position={'x': float(x * 1000), 'y': float(altura_mm),
                                            'z': float(z * 1000)},
                                  rotation={'x': 0.0, 'y': float(yaw_deg), 'z': 0.0})
