#!/usr/bin/env python3
"""
Práctica 3 — Interfaz ROS 2 con el Robobo (la misma en simulación y real).

Topics y servicios del puente robobo_ros2 (namespace /robobo/robot_<n>/):
  smartphone/camera/image_raw     sensor_msgs/Image (bgr8)     carril
  smartphone/detected_object      robobo_ros2_interfaces/DetectedObject   guía
  base/ir                         std_msgs/Int32MultiArray     IR
  base/pan/position, tilt/position std_msgs/Int32              atril
  base/cmd_vel                    geometry_msgs/Twist          acción
  base/move_pan, base/move_tilt   servicios MovePan / MoveTilt
  smartphone/start_object_recognition                         (se llama al arrancar)

El puente se lanza con los módulos de cámara y reconocimiento de objetos:
  ros2 run robobo_ros2 robobo_container --ros-args -p ip:=<IP> \\
       -p modules:="['camera','object_recognition']"

Las imágenes llegan a ~10-30 Hz y pesan ~1 MB: el callback sólo guarda el
último mensaje y su instante de llegada; se decodifica cuando se necesita
(una vez por paso de control).
"""

import time

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from std_msgs.msg import Int32, Int32MultiArray
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image

from robobo_ros2_interfaces.msg import DetectedObject

try:
    from robobo_ros2_interfaces.srv import MoveTilt, MovePan, StartObjectRecognition
except ImportError:
    MoveTilt = MovePan = StartObjectRecognition = None

from p3_comun import proximidad_ir


class InterfazRobot:

    def __init__(self, perfil, percepcion_guia, nombre_nodo='p3_seguidor'):
        self.perfil = perfil
        self.guia = percepcion_guia
        seg = perfil['seguridad']
        self.keepalive_s = float(seg['keepalive_s'])
        ns = '/robobo/robot_{}'.format(perfil['robot']['nombre_ros'])
        # camara.espejo: la imagen (y las cajas del detector) llegan en espejo
        # horizontal (RoboboSim con FlipPhoneCamera). Se deshace aquí y en p3_guia.
        self.espejo = bool(perfil['camara'].get('espejo', False))

        if not rclpy.ok():
            rclpy.init()
        self.nodo = Node(nombre_nodo)

        self.pub_vel = self.nodo.create_publisher(Twist, ns + '/base/cmd_vel', 10)
        self._t_pub = 0.0
        self._orden = (0.0, 0.0)

        qos_img = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                             history=HistoryPolicy.KEEP_LAST)
        self._img_msg = None
        self.t_imagen = 0.0               # instante local de llegada de la última imagen
        self.n_imagenes = 0
        self.nodo.create_subscription(Image, ns + '/smartphone/camera/image_raw', self._cb_img, qos_img)

        self.n_detecciones = 0
        self.ultimas_etiquetas = {}       # etiqueta -> (veces, confianza máx., x máx., y máx.)
        self.nodo.create_subscription(DetectedObject, ns + '/smartphone/detected_object',
                                      self._cb_det, 10)

        self.ir = None
        self.nodo.create_subscription(Int32MultiArray, ns + '/base/ir', self._cb_ir, 10)
        self.pan_deg = None
        self.tilt_deg = None
        self.nodo.create_subscription(Int32, ns + '/base/pan/position', self._cb_pan, 10)
        self.nodo.create_subscription(Int32, ns + '/base/tilt/position', self._cb_tilt, 10)

        self.cli_tilt = self.nodo.create_client(MoveTilt, ns + '/base/move_tilt') if MoveTilt else None
        self.cli_pan = self.nodo.create_client(MovePan, ns + '/base/move_pan') if MovePan else None
        self.cli_obj = (self.nodo.create_client(StartObjectRecognition,
                                                ns + '/smartphone/start_object_recognition')
                        if StartObjectRecognition else None)
        self._pan_futuro = None
        self.pan_objetivo = None

    # -----------------------------------------------------------------
    # Callbacks
    # -----------------------------------------------------------------

    def _cb_img(self, msg):
        self._img_msg = msg
        self.t_imagen = time.time()
        self.n_imagenes += 1

    def _cb_det(self, msg):
        self.n_detecciones += 1
        n, c, xm, ym = self.ultimas_etiquetas.get(msg.label, (0, 0.0, 0, 0))
        self.ultimas_etiquetas[msg.label] = (n + 1, max(c, msg.confidence), max(xm, msg.x), max(ym, msg.y))
        self.guia.recibir(msg.x, msg.y, msg.width, msg.height, msg.confidence, msg.label,
                          msg.timestamp)

    def _cb_ir(self, msg):
        self.ir = list(msg.data)

    def _cb_pan(self, msg):
        self.pan_deg = float(msg.data)

    def _cb_tilt(self, msg):
        self.tilt_deg = float(msg.data)

    # -----------------------------------------------------------------
    # Lectura
    # -----------------------------------------------------------------

    def imagen(self):
        """(imagen BGR uint8, antigüedad en s) de la última imagen, o (None, inf)."""
        m = self._img_msg
        if m is None:
            return None, float('inf')
        datos = np.frombuffer(m.data, dtype=np.uint8)
        canales = 3 if m.encoding in ('bgr8', 'rgb8') else 4 if m.encoding in ('bgra8', 'rgba8') else 1
        img = datos.reshape(m.height, m.step)[:, :m.width * canales].reshape(m.height, m.width, canales)
        if canales == 1:
            img = np.repeat(img, 3, axis=2)
        elif m.encoding.startswith('rgb'):
            img = img[:, :, 2::-1]
        elif canales == 4:
            img = img[:, :, :3] if m.encoding.startswith('bgr') else img[:, :, 2::-1]
        if self.espejo:                   # imagen en espejo: se devuelve como la ve el robot
            img = img[:, ::-1]
        return np.ascontiguousarray(img), time.time() - self.t_imagen

    def resolucion(self):
        m = self._img_msg
        return (m.width, m.height) if m is not None else None

    def ir_frontal(self):
        if self.ir is None:
            return 0.0
        c = self.perfil['ir']
        return max(proximidad_ir(self.ir[i], c['saturacion']) for i in c['indices'] if i < len(self.ir))

    def moviendose(self):
        return abs(self._orden[0]) > 0.005 or abs(self._orden[1]) > 0.01

    # -----------------------------------------------------------------
    # Actuación
    # -----------------------------------------------------------------

    def publicar(self, v_cmd, w_cmd):
        msg = Twist()
        msg.linear.x = float(v_cmd)
        msg.angular.z = float(w_cmd)
        self.pub_vel.publish(msg)
        self._t_pub = time.time()
        self._orden = (float(v_cmd), float(w_cmd))

    def mantener(self):
        """Re-publica la orden cada keepalive_s (el puente para las ruedas a los 0,5 s)."""
        if time.time() - self._t_pub >= self.keepalive_s:
            self.publicar(*self._orden)

    def esperar(self, segundos):
        """Deja pasar el tiempo procesando mensajes y manteniendo la orden."""
        t0 = time.time()
        while True:
            restante = segundos - (time.time() - t0)
            if restante <= 0:
                return
            rclpy.spin_once(self.nodo, timeout_sec=min(0.01, restante))
            self.mantener()

    def esperar_imagen_nueva(self, desde, maximo_s):
        """Bloquea hasta una imagen llegada después de 'desde' (o maximo_s). True si llega."""
        t0 = time.time()
        while self.t_imagen <= desde:
            if time.time() - t0 > maximo_s:
                return False
            rclpy.spin_once(self.nodo, timeout_sec=0.01)
            self.mantener()
        return True

    def detener(self):
        for _ in range(3):
            self.publicar(0.0, 0.0)
            time.sleep(0.03)

    def _llamar(self, cliente, req, esperar=True, timeout=6.0):
        if cliente is None or not cliente.wait_for_service(timeout_sec=1.0):
            return None
        futuro = cliente.call_async(req)
        if esperar:
            t0 = time.time()
            while not futuro.done() and time.time() - t0 < timeout:
                rclpy.spin_once(self.nodo, timeout_sec=0.02)
                self.mantener()
        return futuro

    def colocar_tilt(self, angulo=None, velocidad=50.0):
        angulo = self.perfil['camara']['tilt_deg'] if angulo is None else angulo
        if angulo is None or MoveTilt is None:
            return
        req = MoveTilt.Request()
        req.angle = float(angulo)
        req.speed = float(velocidad)
        self._llamar(self.cli_tilt, req)

    def colocar_pan(self, angulo, velocidad=40, esperar=True):
        """Mueve el pan. Con esperar=False no bloquea (durante los pasos)."""
        if MovePan is None:
            return
        if not esperar and self._pan_futuro is not None and not self._pan_futuro.done():
            return                            # sigue la orden anterior; no se acumulan
        req = MovePan.Request()
        req.angle = int(round(angulo))
        req.speed = int(velocidad)
        self.pan_objetivo = float(angulo)
        self._pan_futuro = self._llamar(self.cli_pan, req, esperar=esperar)

    def iniciar_reconocimiento(self):
        if StartObjectRecognition is not None:
            self._llamar(self.cli_obj, StartObjectRecognition.Request(), timeout=3.0)

    def cerrar(self):
        try:
            self.detener()
        except Exception:
            pass
        try:
            self.nodo.destroy_node()
        except Exception:
            pass
