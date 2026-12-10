#!/usr/bin/env python3
"""
Práctica 3 — Diagnóstico, capturas y calibraciones (sim y real).

Se ejecutan ANTES de entrenar (simulación) y antes de la demostración
(real), con el perfil correspondiente. Las que llevan --guardar escriben el
resultado en el perfil; todas dejan un CSV en calibracion/ para las figuras
de la memoria (p3_figuras.py).

  --diagnostico          topics, frecuencias, resolución, etiquetas del detector
                         y, en simulación, robots y objetos de la escena
  --grabar-linea         (sim) línea central del carril = trayectoria del guía
  --calibrar-movimiento  factor_v y factor_w (escalado de la acción) y, en sim,
                         la convención de rumbo
  --barrido-tilt         carril y guía vistos con cada inclinación de la cámara
  --calibrar-guia        distancia frente al tamaño aparente (k, p) y campo de
                         visión; en real con el guía a 0,25 / 0,35 / 0,50 m
  --calibrar-carril      ancho del carril en la imagen y desplazamiento
                         percibido frente al real
  --capturar             guarda imágenes + detecciones (+ verdad del terreno)
                         para ajustar los umbrales con p3_carril.py

Ejemplos:
  python3 p3_herramientas.py --diagnostico --guardar
  python3 p3_herramientas.py --grabar-linea
  python3 p3_herramientas.py --calibrar-guia --guardar
  python3 p3_herramientas.py --calibrar-guia --perfil perfil_real.json --distancias 0.25,0.35,0.5 --guardar
  python3 p3_herramientas.py --capturar --colocar 60
"""

import argparse
import copy
import csv
import math
import os
import time

import numpy as np

import p3_comun
from p3_comun import cargar_perfil, guardar_perfil, es_simulacion, ConvencionRumbo, angulo_hacia

RUTA_CAL = 'calibracion'


def lista(texto):
    return [float(v) for v in texto.split(',') if v.strip()]


def crear_env(perfil, sin_linea=False):
    """Entorno en modo ejecución, sin aleatorización: da acceso al robot, a
    la percepción y (en sim) al simulador y a la colocación."""
    from p3_env import SeguidorEnv
    if sin_linea and es_simulacion(perfil):
        perfil = copy.deepcopy(perfil)
        perfil['simulador']['archivo_linea_central'] = ''
    return SeguidorEnv(perfil, modo='ejecucion', aleatorizar=False)


def escribir_csv(ruta, cabecera, filas):
    os.makedirs(os.path.dirname(ruta) or '.', exist_ok=True)
    with open(ruta, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(cabecera)
        w.writerows(filas)
    print('-> ' + ruta)


def leer_float(mensaje):
    while True:
        t = input(mensaje).strip().replace(',', '.')
        if t == '':
            return None
        try:
            return float(t)
        except ValueError:
            print('  Número no válido.')


# =====================================================================
# --diagnostico
# =====================================================================

def modo_diagnostico(a, perfil):
    """Comprueba la cadena completa y mide lo que el perfil necesita saber."""
    from p3_guia import PercepcionGuia
    from p3_robot import InterfazRobot
    if es_simulacion(perfil):
        from p3_simulador import ClienteSim
        print('\n== Simulador ==')
        try:
            cli = ClienteSim(perfil, comprobar_guia=False)
            t0 = time.time()           # los objetos llegan una vez por segundo
            while time.time() - t0 < 4.0 and not (cli.listar()[1] and len(cli.llegadas_guia()) >= 3):
                time.sleep(0.1)
            robots, objetos = cli.listar()
            ll = cli.llegadas_guia()
            if len(ll) >= 2:
                print('Posición del guía: llega cada {:.2f} s (mediana); velocidad ahora {:.3f} m/s'.format(
                    float(np.median(np.diff([t for t, _ in ll]))), cli.velocidad_guia()))
            print('Robots : {}'.format(robots))
            print('Objetos: {}'.format(objetos))
            print('Seguidor (x, z, yaw): {}'.format(tuple(round(v, 3) for v in cli.seguidor()[:3])))
            try:
                print('Guía según el perfil ({} {}): {}'.format(cli.guia_tipo, cli.guia_id, cli.guia()))
            except Exception as e:
                print('*** No se encuentra el guía del perfil ({}). Pon en simulador.guia el robot u '
                      'objeto que corresponda de las listas de arriba.'.format(e))
            cli.cerrar()
        except Exception as e:
            print('*** No se puede conectar con RoboboSim: {}'.format(e))

    print('\n== Robot (ROS 2) durante {} s ==  (mueve el guía por delante si puedes)'.format(a.segundos))
    guia = PercepcionGuia(perfil)
    robot = InterfazRobot(perfil, guia, 'p3_diagnostico')
    robot.iniciar_reconocimiento()
    robot.colocar_tilt()
    t_imgs = []
    n0 = robot.n_imagenes
    t0 = time.time()
    ultimo = 0
    vis = []
    while time.time() - t0 < a.segundos:
        robot.esperar(0.05)
        if robot.n_imagenes != ultimo:
            ultimo = robot.n_imagenes
            t_imgs.append(robot.t_imagen)
        vis.append(guia.visible(time.time(), False))
    dur = time.time() - t0
    n_img = robot.n_imagenes - n0
    res = robot.resolucion()
    fps = n_img / dur
    print('Imágenes: {} en {:.1f} s -> {:.1f} Hz (esperada {} Hz). Resolución: {}'.format(
        n_img, dur, fps, perfil['camara']['frecuencia_esperada_hz'], res))
    if len(t_imgs) > 2:
        dt = np.diff(t_imgs)
        print('  Intervalo entre imágenes: mediana {:.3f} s, p95 {:.3f} s, máx {:.3f} s'.format(
            np.median(dt), np.percentile(dt, 95), dt.max()))
    if n_img == 0:
        print('*** No llegan imágenes: ¿puente con modules:="[\'camera\',\'object_recognition\']"?')
    print('Detecciones (detected_object): {} mensajes ({:.1f}/s). Detecciones nuevas del guía: {}. '
          'Visible el {:.0f} % del tiempo.'.format(robot.n_detecciones, robot.n_detecciones / dur,
                                                   guia.n_nuevas, 100 * np.mean(vis) if vis else 0))
    for et, (n, c, xm, ym) in robot.ultimas_etiquetas.items():
        print('  etiqueta "{}": {} veces, confianza máx {:.2f}, x máx {} px, y máx {} px'.format(et, n, c, xm, ym))
    if guia._det is not None:
        print('  Última detección: {}'.format(guia._det))
        if not guia._det['ts']:
            print('  El detector NO informa del timestamp: la caducidad se decide por la caja.')
    print('  Del guía: {} buenas ({:.1f}/s), {} fantasma descartadas, {} con confianza < {} {}'.format(
        guia.n_nuevas, guia.n_nuevas / dur, guia.descartadas, len(guia.baja_confianza), guia.conf_min,
        '(entre {:.2f} y {:.2f})'.format(min(guia.baja_confianza), max(guia.baja_confianza))
        if guia.baja_confianza else ''))
    if guia.fuera_de_rango:
        print('*** {} detecciones con x/y por encima de guia.resolucion_deteccion_px = {}: corrígela.'.format(
            guia.fuera_de_rango, perfil['guia']['resolucion_deteccion_px']))
    print('IR: {}   pan: {}   tilt: {}'.format(robot.ir, robot.pan_deg, robot.tilt_deg))

    img, edad = robot.imagen()
    if img is not None:
        try:
            import cv2
            from p3_carril import DetectorCarril
            os.makedirs(RUTA_CAL, exist_ok=True)
            ruta = os.path.join(RUTA_CAL, 'diagnostico_{}.png'.format(perfil['entorno']))
            cv2.imwrite(ruta, img)
            det = DetectorCarril(perfil)
            r = det.detectar(img, guia.caja_normalizada(), depurar=True)
            cv2.imwrite(ruta.replace('.png', '_carril.png'), det.dibujar(r))
            print('Imagen y detección de carril guardadas en {} (validez {:.2f}).'.format(ruta, r['valido']))
            caja = guia.caja_normalizada()
            if caja is not None:
                # Caja del guía tal como la usa el programa (tras el espejo): tiene que
                # caer encima del guía. Si cae en el lado contrario, cambia guia.espejo_caja.
                cx, cy, bw, bh = caja
                hh, ww = img.shape[:2]
                vista = img.copy()
                cv2.rectangle(vista, (int((cx - bw / 2) * ww), int((cy - bh / 2) * hh)),
                              (int((cx + bw / 2) * ww), int((cy + bh / 2) * hh)), (0, 255, 0), 4)
                cv2.imwrite(ruta.replace('.png', '_caja.png'), vista)
                print('Caja del guía dibujada en {}: tiene que caer ENCIMA del guía (x = {:.0f} px).'.format(
                    ruta.replace('.png', '_caja.png'), cx * ww))
        except Exception as e:
            print('No se pudo guardar la imagen: {}'.format(e))
    robot.cerrar()

    if a.guardar and res:
        perfil['camara']['resolucion_px'] = list(res)
        if fps > 0:
            perfil['camara']['frecuencia_esperada_hz'] = round(fps, 1)
        guardar_perfil(perfil)
        print('Guardado en {}: resolución y frecuencia de la cámara. Las etiquetas y la resolución de '
              'las detecciones se ponen a mano a la vista de lo anterior.'.format(perfil['_ruta']))


# =====================================================================
# --grabar-linea (sim)
# =====================================================================

def modo_grabar_linea(a, perfil):
    """Graba la trayectoria del guía durante una vuelta: es la línea central
    del carril exterior (el guía circula por su centro).

    Para que el guía no se pare esperando al seguidor (si lo hace) y para
    que no se lo encuentre al cerrar la vuelta, cada segundo se coloca al
    seguidor 0,45 m por detrás del guía sobre la trayectoria ya grabada.
    Termina al volver al punto de partida (o con Ctrl-C) y da también la
    velocidad del guía (para justificar v_max).
    """
    env = crear_env(perfil, sin_linea=True)
    env.reset(options={'reinicio': 'escena'})
    env.robot.detener()
    # Sólo posiciones RECIBIDAS (sin extrapolar): RoboboSim manda la del guía
    # una vez por segundo, así que salen puntos cada ~0,05-0,25 m.
    env.sim.esperar_guia_nuevo(time.time())
    t_ult, g = env.sim.llegadas_guia()[-1]
    puntos, muestras = [g], [(t_ult, g[0], g[1])]
    inicio, recorrido, t0, t_col = g, 0.0, time.time(), 0.0
    print('Grabando la vuelta del guía (Ctrl-C para cortar)...')
    try:
        while time.time() - t0 < 1800:
            env.robot.esperar(0.05)
            if a.acompanar and recorrido < 0.6 and time.time() - t_col > 2.0:
                # El guía de RoboboCity espera a que el seguidor se acerque: se le
                # pone 0,4 m por detrás (en la recta seguidor-guía, que es la de salida).
                t_col = time.time()
                f = np.array(env.sim.seguidor()[:2])
                if np.linalg.norm(g - f) > 0.45:
                    u = (g - f) / np.linalg.norm(g - f)
                    q = g - 0.4 * u
                    env.sim.colocar_seguidor(q[0], q[1], env.rumbo.a_yaw(angulo_hacia(q, g)))
            nuevas = [(t, p) for t, p in env.sim.llegadas_guia() if t > t_ult]
            if not nuevas:
                continue
            for t, p in nuevas:
                muestras.append((t, p[0], p[1]))
            t_ult, g = nuevas[-1]
            paso = np.linalg.norm(g - puntos[-1])
            if paso >= 0.01:
                puntos.append(g)
                recorrido += paso
                print('  {:5d} puntos, {:5.2f} m'.format(len(puntos), recorrido), end='\r')
            if a.acompanar and time.time() - t_col > 1.0 and recorrido > 0.6:
                t_col = time.time()
                p = np.array(puntos)
                acum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
                j = int(np.searchsorted(acum, acum[-1] - 0.45))
                q = p[max(j, 0)]
                rumbo = angulo_hacia(q, g)
                env.sim.colocar_seguidor(q[0], q[1], env.rumbo.a_yaw(rumbo))
            if recorrido > 2.0 and np.linalg.norm(g - inicio) < 0.3:
                break
    except KeyboardInterrupt:
        pass
    finally:
        env.close()
    p = np.array(puntos)
    hueco = float(np.linalg.norm(p[-1] - p[0]))
    n = int(hueco / 0.01)
    if n > 1:
        p = np.vstack([p, p[-1] + np.outer(np.linspace(0, 1, n + 1)[1:-1], p[0] - p[-1])])
    ruta = perfil['simulador']['archivo_linea_central']
    np.save(ruta, p)
    escribir_csv(ruta.replace('.npy', '.csv'), ['x_m', 'z_m'], p.tolist())
    print('Línea central: {} puntos, {:.2f} m, hueco cerrado {:.2f} m -> {}'.format(
        len(p), recorrido + hueco, hueco, ruta))
    m = np.array(muestras)
    vel, j = [], 0
    for i in range(len(m)):
        while j < len(m) and m[j, 0] - m[i, 0] < 0.5:
            j += 1
        if j >= len(m):
            break
        vel.append(np.hypot(m[j, 1] - m[i, 1], m[j, 2] - m[i, 2]) / (m[j, 0] - m[i, 0]))
    vel = np.array(vel)
    if len(vel):
        print('Velocidad del guía (m/s): p5 {:.3f}  mediana {:.3f}  p95 {:.3f}  máx {:.3f}; '
              'parado (< 0,015) el {:.0f} % del tiempo'.format(
                  *np.percentile(vel, [5, 50, 95]), vel.max(), 100 * np.mean(vel < 0.015)))
        escribir_csv(os.path.join(RUTA_CAL, 'velocidad_guia.csv'), ['t_s', 'v_ms'],
                     [[round(m[i, 0] - m[0, 0], 3), round(v, 4)] for i, v in enumerate(vel)])


# =====================================================================
# --calibrar-movimiento
# =====================================================================

V_CMD, W_CMD = 0.064, 0.669         # dan velocidades de rueda enteras en el puente


def modo_calibrar_movimiento(a, perfil):
    """factor_v y factor_w = velocidad real / pedida.

    Sim: recta 3 s, giro 2 s, recta 3 s medidos con la verdad del terreno
    (también da la convención de rumbo). Real: recta y giro cronometrados; se
    introducen a mano la distancia recorrida y el ángulo girado.
    """
    env = crear_env(perfil)
    acc = perfil['politica']['accion']
    try:
        if es_simulacion(perfil):
            env.reset(options={'reinicio': 'escena'})
            env.robot.detener()
            muestras = []

            def mover(v, w, seg, tramo):
                env.robot.publicar(v, w)
                t0 = time.time()
                while time.time() - t0 < seg:
                    env.robot.esperar(0.05)
                    x, z, yaw, _ = env.sim.seguidor()
                    muestras.append((time.time() - t0, x, z, yaw, tramo))
                env.robot.detener()
                env.robot.esperar(0.6)

            mover(V_CMD, 0.0, 3.0, 'recta1')
            mover(0.0, W_CMD, 2.0, 'giro')
            mover(V_CMD, 0.0, 3.0, 'recta2')
            m = np.array([r[:4] for r in muestras], float)
            tr = np.array([r[4] for r in muestras])
            fv, yaws, rumbos = [], [], []
            for tramo in ('recta1', 'recta2'):
                s = m[(tr == tramo) & (m[:, 0] >= 0.5)]
                if len(s) < 5:
                    continue
                fv.append(np.hypot(s[-1, 1] - s[0, 1], s[-1, 2] - s[0, 2]) / (s[-1, 0] - s[0, 0]) / V_CMD)
                for i in range(len(s) - 1):
                    j = i + 1
                    while j < len(s) and np.hypot(s[j, 1] - s[i, 1], s[j, 2] - s[i, 2]) < 0.02:
                        j += 1
                    if j < len(s):
                        rumbos.append(angulo_hacia(s[i, 1:3], s[j, 1:3]))
                        yaws.append(0.5 * (s[i, 3] + s[j, 3]))
            g = m[(tr == 'giro') & (m[:, 0] >= 0.4)]
            dyaw = np.degrees(np.unwrap(np.radians(g[:, 3])))
            fw = abs(math.radians(dyaw[-1] - dyaw[0]) / (g[-1, 0] - g[0, 0])) / W_CMD
            factor_v = float(np.mean(fv))
            print('factor_v = {:.3f}   factor_w = {:.3f}'.format(factor_v, fw))
            if len(rumbos) > 6:
                signo, off, R = ConvencionRumbo.estimar(yaws, rumbos)
                print('Rumbo = {:+d}·rotation.y {:+.1f}°  (R = {:.3f})'.format(signo, off, R))
                if R > 0.95:
                    perfil['simulador']['rumbo'] = {'signo': signo, 'offset_deg': round(off, 1)}
        else:
            T = a.segundos
            input('\nRecta: deja al robot con {:.1f} m libres delante y pulsa Enter...'.format(V_CMD * T * 2.5))
            env.robot.publicar(V_CMD, 0.0)
            env.robot.esperar(T)
            env.robot.detener()
            d = leer_float('Distancia recorrida (m): ')
            input('Giro en el sitio durante {:.0f} s: pulsa Enter...'.format(T / 2))
            env.robot.publicar(0.0, W_CMD)
            env.robot.esperar(T / 2)
            env.robot.detener()
            ang = leer_float('Ángulo girado (grados, sumando vueltas completas): ')
            factor_v = d / (V_CMD * T) if d else acc['factor_v']
            fw = math.radians(ang) / (W_CMD * T / 2) if ang else acc['factor_w']
            print('factor_v = {:.3f}   factor_w = {:.3f}'.format(factor_v, fw))
        os.makedirs(RUTA_CAL, exist_ok=True)
        escribir_csv(os.path.join(RUTA_CAL, 'movimiento_{}.csv'.format(perfil['entorno'])),
                     ['v_cmd', 'w_cmd', 'factor_v', 'factor_w'], [[V_CMD, W_CMD, factor_v, fw]])
        if a.guardar:
            acc['factor_v'], acc['factor_w'] = round(factor_v, 3), round(fw, 3)
            guardar_perfil(perfil)
            print('Guardado en ' + perfil['_ruta'])
    finally:
        env.close()


# =====================================================================
# --calibrar-guia
# =====================================================================

def modo_calibrar_guia(a, perfil):
    """Tamaño aparente del guía frente a su distancia real -> k, p.

    Sim: el seguidor se coloca detrás del guía a cada distancia (y con giros
    de ±giro grados, para el campo de visión) y se registran las
    detecciones nuevas con la separación real en ese instante. Real: el
    operador coloca el guía a cada distancia (centro a centro) y pulsa Enter.

    Mismo procedimiento que --caracterizar de la P1 (p1_seguidor.py):
    distancias de lejos a cerca, giros laterales sólo desde 0,40 m (más
    cerca el guía se sale del encuadre y la caja sale recortada) y, tras cada
    colocación, se descartan las detecciones de imágenes anteriores a ella
    (el detector republica la última caja cada 0,2 s). Los ajustes son
    ajustar_distancia y ajustar_fov de la P1.
    """
    env = crear_env(perfil)
    filas = []
    distancias = sorted(lista(a.distancias), reverse=True)     # de lejos a cerca, como en la P1
    try:
        sim = es_simulacion(perfil)
        if sim:
            env.reset(options={'reinicio': 'escena'})
        for d in distancias:
            giros = [0.0, -a.giro, a.giro] if sim and d >= 0.40 else [0.0]
            for giro in giros:
                if sim:
                    env.colocar_seguidor_detras(d, 0.0, giro)
                else:
                    input('\nColoca el guía a {:.2f} m (centro a centro) delante del seguidor, centrado, '
                          'y pulsa Enter...'.format(d))
                # Lo que llega mientras se asienta la imagen es de antes de colocar.
                env.robot.esperar(a.asentar)
                n0, t0 = env.guia.n_nuevas, time.time()
                while env.guia.n_nuevas - n0 < a.muestras and time.time() - t0 < 6.0:
                    antes = env.guia.n_nuevas
                    env.robot.esperar(0.03)
                    if env.guia.n_nuevas > antes:
                        r = env.guia.actualizar(time.time(), False)
                        cx = env.guia.caja_normalizada()[0]
                        if sim:
                            m = env._medidas()
                            d_real = m['separacion']
                            ang = math.radians(m['desviacion_deg'])
                        else:
                            d_real, ang = d, float('nan')
                        filas.append([round(d_real, 4), round(r['tamano'], 5), round(2 * cx - 1, 4),
                                      round(ang, 4), giro, round(r['conf'], 3)])
                print('  d = {:.2f} m, giro {:+.0f}°: {} detecciones'.format(d, giro, env.guia.n_nuevas - n0))
    finally:
        env.close()
    if len(filas) < 5:
        raise SystemExit('Muy pocas detecciones: revisa el detector con --diagnostico.')
    f = np.array(filas, float)
    escribir_csv(os.path.join(RUTA_CAL, 'guia_{}.csv'.format(perfil['entorno'])),
                 ['d_real_m', 'tamano', 'x_caja', 'angulo_real_rad', 'giro_deg', 'confianza'], filas)
    # Para la distancia, sólo cajas lejos del borde: con el guía cortado por el
    # borde de la imagen el tamaño no vale (en sim: p 0,29 y error 0,14 m con
    # ellas; p 0,69 y error 0,035 m sin ellas).
    # Y sólo de frente (giro 0): girado, el guía se ve en diagonal y la caja es
    # más ancha (en sim: error 0,10 m con las giradas; 0,055 m sin ellas).
    sel = (np.abs(f[:, 2]) < 0.6) & (f[:, 4] == 0)
    enteras = f[sel] if np.sum(sel) >= 5 else f
    k, p, rmse = p3_comun.ajustar_distancia(enteras[:, 1], enteras[:, 0])
    print('d = {:.4f} · tamano^(-{:.3f})   error RMS {:.3f} m  ({} de {} muestras: caja lejos del borde)'.format(
        k, p, rmse, len(enteras), len(f)))
    g = perfil['guia']
    if a.guardar:
        g['distancia_k'], g['distancia_p'] = round(k, 4), round(p, 3)
    ok = ~np.isnan(f[:, 3]) & (np.abs(f[:, 2]) > 0.05)
    if ok.sum() > 5:
        fov, signo, rmse_ang = p3_comun.ajustar_fov(f[ok, 2], f[ok, 3])
        # En la convención del simulador, desviación > 0 = guía hacia +x del rumbo.
        print('Campo de visión horizontal {:.1f}° (error RMS {:.1f}°); x de la caja y ángulo real {}'.format(
            fov, rmse_ang, 'con el mismo signo' if signo > 0 else 'con signo OPUESTO'))
        if a.guardar:
            g['fov_horizontal_deg'] = round(fov, 1)
    if a.guardar:
        guardar_perfil(perfil)
        print('Guardado en ' + perfil['_ruta'])


# =====================================================================
# --calibrar-carril
# =====================================================================

def modo_calibrar_carril(a, perfil):
    """Ancho del carril en la imagen y desplazamiento percibido frente al real.

    Sim: el seguidor se coloca centrado en el carril en varios puntos de la
    vuelta (ancho), y luego con desplazamientos laterales conocidos (se
    compara la salida 'desplazamiento' con el error lateral real). Real: el
    operador coloca el robot centrado (y luego desplazado lo que indique).
    """
    from p3_carril import DetectorCarril
    env = crear_env(perfil)
    det = DetectorCarril(perfil)
    anchos, comp = [], []
    sim = es_simulacion(perfil)

    def foto():
        env.robot.esperar_imagen_nueva(time.time(), 1.0)
        img, _ = env.robot.imagen()
        env.guia.actualizar(time.time(), False)
        return img, env.guia.caja_normalizada() if env.guia.visible(time.time(), False) else None

    try:
        if sim:
            if env.linea is None:
                raise SystemExit('Hace falta la línea central (--grabar-linea).')
            env.reset(options={'reinicio': 'escena'})
            for i in range(a.posiciones):
                env.colocar_seguidor_detras(0.45 + 0.05 * (i % 3))
                img, caja = foto()
                anchos += det.medir_anchos(img, caja)
            ajustar_ancho(perfil, anchos)
            for lat in lista(a.laterales):
                for _ in range(2):
                    env.colocar_seguidor_detras(0.45, lat)
                    img, caja = foto()
                    det.reiniciar()
                    r = det.detectar(img, caja)
                    m = env._medidas()
                    comp.append([round(m['error_lateral'], 4), round(r['desplazamiento'], 4),
                                 round(r['valido'], 3), round(r['angulo'], 4)])
        else:
            for i in range(a.posiciones):
                input('\nColoca el robot CENTRADO en el carril, recto (posición {}/{}), y pulsa Enter...'
                      .format(i + 1, a.posiciones))
                img, caja = foto()
                anchos += det.medir_anchos(img, caja)
            ajustar_ancho(perfil, anchos)
            while True:
                e = leer_float('Desplaza el robot lateralmente y escribe cuánto (m, + hacia el interior '
                               'del anillo; vacío para terminar): ')
                if e is None:
                    break
                img, caja = foto()
                det.reiniciar()
                r = det.detectar(img, caja)
                comp.append([e, round(r['desplazamiento'], 4), round(r['valido'], 3), round(r['angulo'], 4)])
                print('  desplazamiento percibido {:+.3f}, validez {:.2f}'.format(r['desplazamiento'], r['valido']))
    finally:
        env.close()

    if comp:
        escribir_csv(os.path.join(RUTA_CAL, 'carril_{}.csv'.format(perfil['entorno'])),
                     ['error_lateral_m', 'desplazamiento', 'validez', 'angulo'], comp)
        c = np.array(comp, float)
        ok = c[:, 2] > 0.3
        if ok.sum() > 3:
            pend = np.polyfit(c[ok, 0], c[ok, 1], 1)[0]
            corr = np.corrcoef(c[ok, 0], c[ok, 1])[0, 1]
            print('desplazamiento percibido = {:+.2f} · e (m)   correlación {:+.2f}  ({} de {} válidas)'.format(
                pend, corr, ok.sum(), len(c)))
            print('  (Con e > 0 hacia el interior, el signo esperado depende del sentido de la vuelta: '
                  'lo importante es que la relación sea monótona y la misma en sim y real.)')
            if sim and abs(corr) > 0.9:
                # desplazamiento = ±1 con el centro del robot sobre la línea:
                # el semiancho del carril es 1/|pendiente|.
                semi = 1.0 / abs(pend)
                print('Semiancho del carril estimado: {:.3f} m (ancho {:.3f} m)'.format(semi, 2 * semi))
                if a.guardar:
                    cr = perfil['simulador']['carril_real']
                    cr['ancho_carril_m'] = round(2 * semi, 3)
                    cr['calzada_exterior_m'] = round(semi + 0.05, 3)
                    cr['calzada_interior_m'] = round(3 * semi + 0.05, 3)
                    print('  -> carril_real: ancho {ancho_carril_m}, calzada [-{calzada_exterior_m}, '
                          '+{calzada_interior_m}] m (dos carriles, 5 cm de margen)'.format(**cr))
    if a.guardar:
        guardar_perfil(perfil)
        print('Guardado en ' + perfil['_ruta'])


def ajustar_ancho(perfil, anchos):
    """Ajusta (en memoria) ancho_carril_frac con las filas medidas con el
    robot centrado. Se hace ANTES de medir desplazamientos, porque el
    desplazamiento se normaliza con este ancho."""
    if len(anchos) < 6:
        print('Pocas filas con las dos líneas ({}): revisa ROI y umbrales con p3_carril.py. '
              'Se mantiene ancho_carril_frac.'.format(len(anchos)))
        return
    u, w = np.array(anchos).T
    b, m_ = np.polynomial.polynomial.polyfit(u, w, 1)
    perfil['carril']['ancho_carril_frac'] = {'abajo': round(float(b), 3), 'arriba': round(float(b + m_), 3)}
    print('ancho_carril_frac: abajo {:.3f}  arriba {:.3f}  ({} filas)'.format(b, b + m_, len(u)))


# =====================================================================
# --barrido-tilt
# =====================================================================

def modo_barrido_tilt(a, perfil):
    """Para cada tilt: validez media del carril y guía visible / tamaño."""
    from p3_carril import DetectorCarril
    import cv2
    env = crear_env(perfil)
    det = DetectorCarril(perfil)
    filas = []
    carpeta = os.path.join(RUTA_CAL, 'tilt_{}'.format(perfil['entorno']))
    os.makedirs(carpeta, exist_ok=True)
    try:
        sim = es_simulacion(perfil)
        if sim:
            env.reset(options={'reinicio': 'escena'})
        else:
            input('\nColoca el guía a ~0,35 m delante del seguidor, en el carril, y pulsa Enter...')
        for tilt in lista(a.tilts):
            env.robot.colocar_tilt(tilt)
            if sim:
                env.colocar_seguidor_detras(0.35)
            env.robot.esperar(0.8)
            vals, vis, tams = [], [], []
            for i in range(a.muestras):
                env.robot.esperar_imagen_nueva(time.time(), 1.0)
                img, _ = env.robot.imagen()
                g = env.guia.actualizar(time.time(), False)
                r = det.detectar(img, g['caja'], depurar=(i == 0))
                if i == 0:
                    cv2.imwrite(os.path.join(carpeta, 'tilt_{:.0f}.png'.format(tilt)), img)
                    cv2.imwrite(os.path.join(carpeta, 'tilt_{:.0f}_carril.png'.format(tilt)), det.dibujar(r))
                vals.append(r['valido'])
                vis.append(g['visible'])
                tams.append(g['tamano'] if g['visible'] else np.nan)
            filas.append([tilt, round(float(np.mean(vals)), 3), round(float(np.mean(vis)), 3),
                          round(float(np.nanmean(tams)) if np.any(vis) else float('nan'), 4)])
            print('tilt {:5.1f}°: validez carril {:.2f}, guía visible {:.0f} %, tamaño {:.3f}'.format(
                tilt, filas[-1][1], 100 * filas[-1][2], filas[-1][3]))
    finally:
        env.close()
    escribir_csv(os.path.join(RUTA_CAL, 'barrido_tilt_{}.csv'.format(perfil['entorno'])),
                 ['tilt_deg', 'validez_carril', 'guia_visible', 'guia_tamano'], filas)
    print('Imágenes en ' + carpeta)
    # Recomendación automática, como en el --barrido-tilt de la P1: entre los
    # tilts con el guía visible casi siempre, el de mejor validez del carril.
    if not filas:
        return
    f = np.array([r[:3] for r in filas], float)
    candidatos = f[f[:, 2] >= 0.9] if np.any(f[:, 2] >= 0.9) else f
    mejor = candidatos[np.lexsort((-candidatos[:, 2], -candidatos[:, 1]))][0]
    print('Tilt recomendado: {:.0f}° (validez carril {:.2f}, guía visible {:.0f} %).'.format(
        mejor[0], mejor[1], 100 * mejor[2]))
    if a.guardar:
        perfil['camara']['tilt_deg'] = int(round(mejor[0]))
        guardar_perfil(perfil)
        print('Guardado en {}. Pon el mismo camara.tilt_deg en el otro perfil.'.format(perfil['_ruta']))
    else:
        print('Con --guardar se escribe en camara.tilt_deg (debe ser el mismo en LOS DOS perfiles).')


# =====================================================================
# --capturar
# =====================================================================

def modo_capturar(a, perfil):
    """Guarda imágenes con su detección del guía (y, en sim, verdad del terreno).

    Sim con --colocar N: N posiciones aleatorias detrás del guía (separación,
    desplazamiento lateral y rumbo), útiles para ajustar umbrales y
    comparar con el real. Si no, una imagen cada --cada s durante
    --segundos (el robot se mueve a mano o con el guía delante).
    """
    import cv2
    env = crear_env(perfil)
    carpeta = a.carpeta or os.path.join('capturas', '{}_{}'.format(perfil['entorno'], time.strftime('%Y%m%d-%H%M%S')))
    os.makedirs(carpeta, exist_ok=True)
    cab = ['imagen', 't_s', 'guia_visible', 'caja_cx', 'caja_cy', 'caja_w', 'caja_h', 'guia_tamano',
           'guia_d_est_m', 'separacion_m', 'error_lateral_m', 'desviacion_deg']
    filas = []
    sim = es_simulacion(perfil)
    rng = np.random.default_rng(a.semilla)

    def capturar(i):
        env.robot.esperar_imagen_nueva(time.time(), 1.0)
        img, _ = env.robot.imagen()
        g = env.guia.actualizar(time.time(), False)
        nombre = 'img_{:05d}.png'.format(i)
        cv2.imwrite(os.path.join(carpeta, nombre), img)
        caja = g['caja'] or ('', '', '', '')
        fila = [nombre, round(time.time() - t0, 3), int(g['visible'])] + \
            [round(v, 4) if v != '' else '' for v in caja] + [round(g['tamano'], 4), round(g['d'], 3)]
        if sim:
            m = env._medidas()
            fila += [round(m['separacion'], 4), round(m['error_lateral'], 4), round(m['desviacion_deg'], 2)]
        filas.append(fila)

    t0 = time.time()
    try:
        if sim and a.colocar:
            env.reset(options={'reinicio': 'escena'})
            for i in range(a.colocar):
                env.colocar_seguidor_detras(rng.uniform(0.25, 0.7), rng.uniform(-0.1, 0.1), rng.uniform(-15, 15))
                # El detector de objetos tarda: sin esperar, la caja del guía es la
                # de la posición anterior y no tapa al guía en la imagen nueva.
                env.robot.esperar(1.0)
                capturar(i)
                print('  {}/{}'.format(i + 1, a.colocar), end='\r')
        else:
            print('Capturando una imagen cada {} s durante {} s (Ctrl-C para terminar)...'.format(a.cada, a.segundos))
            i = 0
            while time.time() - t0 < a.segundos:
                capturar(i)
                i += 1
                env.robot.esperar(a.cada)
    except KeyboardInterrupt:
        pass
    finally:
        env.close()
        escribir_csv(os.path.join(carpeta, 'capturas.csv'), cab, filas)
    print('{} imágenes en {}.  Ahora:  python3 p3_carril.py --carpeta {} --perfil {}'.format(
        len(filas), carpeta, carpeta, perfil['_ruta']))


# =====================================================================

def main():
    ap = argparse.ArgumentParser(description='P3: diagnóstico y calibraciones.')
    modo = ap.add_mutually_exclusive_group(required=True)
    for m in ('diagnostico', 'grabar-linea', 'calibrar-movimiento', 'calibrar-guia', 'calibrar-carril',
              'barrido-tilt', 'capturar'):
        modo.add_argument('--' + m, action='store_true')
    ap.add_argument('--perfil', default='perfil_sim.json')
    ap.add_argument('--guardar', action='store_true', help='escribe el resultado en el perfil')
    ap.add_argument('--segundos', type=float, default=10.0)
    ap.add_argument('--distancias', default='0.20,0.25,0.30,0.35,0.40,0.50,0.60,0.75,0.90')
    ap.add_argument('--giro', type=float, default=15.0, help='--calibrar-guia: giro lateral (grados)')
    ap.add_argument('--muestras', type=int, default=8)
    ap.add_argument('--asentar', type=float, default=0.6,
                    help='--calibrar-guia: segundos que se descartan tras cada colocación')
    ap.add_argument('--posiciones', type=int, default=8)
    ap.add_argument('--laterales', default='-0.08,-0.05,-0.02,0,0.02,0.05,0.08')
    ap.add_argument('--tilts', default='80,85,90,95,100,105,110')
    ap.add_argument('--colocar', type=int, default=0, help='--capturar en sim: número de colocaciones')
    ap.add_argument('--cada', type=float, default=0.5)
    ap.add_argument('--carpeta', default=None)
    ap.add_argument('--semilla', type=int, default=0)
    ap.add_argument('--sin-acompanar', dest='acompanar', action='store_false',
                    help='--grabar-linea sin recolocar al seguidor detrás del guía')
    a = ap.parse_args()
    perfil = cargar_perfil(a.perfil)
    if (a.grabar_linea) and not es_simulacion(perfil):
        raise SystemExit('--grabar-linea sólo en simulación.')
    {'diagnostico': modo_diagnostico, 'grabar_linea': modo_grabar_linea,
     'calibrar_movimiento': modo_calibrar_movimiento, 'calibrar_guia': modo_calibrar_guia,
     'calibrar_carril': modo_calibrar_carril, 'barrido_tilt': modo_barrido_tilt,
     'capturar': modo_capturar}[next(k for k in ('diagnostico', 'grabar_linea', 'calibrar_movimiento',
                                                  'calibrar_guia', 'calibrar_carril', 'barrido_tilt',
                                                  'capturar') if getattr(a, k))](a, perfil)


if __name__ == '__main__':
    main()
