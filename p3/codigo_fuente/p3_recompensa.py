#!/usr/bin/env python3
"""
Práctica 3 — Función de recompensa (sólo en simulación).

Misma idea que en la P1 (p1_recompensa.py): cada objetivo es un GRADO DE
CUMPLIMIENTO en [0, 1] construido con umbrales que ya fija el problema
(protocolo, geometría de la cámara y del carril), y se combinan con un Y
lógico, el producto, para que ninguno compense a otro sin pesos a mano:

    r_tarea = C_sep(d) · C_ori(θ, visible) · C_carril(e)

  C_sep(d)     d = separación real entre centros (simulador).
               0 en d <= contacto -> 1 en el inicio de la banda; 1 en la
               banda; 1 al final de la banda -> 0 en d >= perdido.
               En C4 el guía se para: la única forma de seguir en la banda
               es pararse también, así que las paradas no necesitan un
               término propio.
  C_ori(θ)     θ = ángulo del guía según la x de su caja (sensor), 0 si no
               se ve. 1 si |θ| <= desviacion_ok; lineal a 0 en el borde de
               la imagen. Premia mantener al guía a la vista.
  C_carril(e)  e = error lateral real respecto al centro del carril
               (simulador; la política lo infiere de la percepción del
               carril). 1 mientras el robot cabe entero en el carril
               (|e| <= (ancho_carril - ancho_robot)/2), lineal a 0 cuando
               su centro está a 1,5 semianchos (ya fuera del carril).

Más dos términos que no son pesos sino consecuencia de la formulación:
  - Moldeado basado en potencial (Ng et al., 1999), F = γ·Φ(s') − Φ(s),
    con Φ = Φ_sep(d) + Φ_carril(e): velocidad con signo hacia el centro de
    la banda y hacia el centro del carril. No cambia la política óptima.
  - Fallo: valor_fallo (−1) en el paso en que el episodio termina por un
    fallo, y valor_contacto en cada paso con contacto (si el contacto no
    termina el episodio, como en la evaluación).

python3 p3_recompensa.py  imprime una tabla de valores (para la memoria).
"""

import math

from p3_comun import rampa


class Recompensa:

    def __init__(self, perfil):
        s = perfil['simulador']
        p = s['protocolo']
        self.d_con = p['contacto_m']
        self.d_min, self.d_max = p['banda_m']
        self.d_perd = p['perdido_m']
        self.d_obj = 0.5 * (self.d_min + self.d_max)
        self.th_ok = math.radians(p['desviacion_ok_deg'])
        self.th_lim = math.radians(perfil['guia']['fov_horizontal_deg']) / 2.0

        c = s['carril_real']
        self.e_ok = (c['ancho_carril_m'] - c['ancho_robot_m']) / 2.0
        self.e_lim = 1.5 * c['ancho_carril_m'] / 2.0

        r = s['recompensa']
        self.gamma = r['gamma']
        self.moldeado = bool(r['moldeado_potencial'])
        self.usar_carril = bool(r.get('carril', True))
        self.valor_fallo = r['valor_fallo']
        self.valor_contacto = r.get('valor_contacto', 0.0)

    def cumplimiento_separacion(self, d):
        return min(rampa(d, self.d_con, self.d_min), rampa(d, self.d_perd, self.d_max))

    def cumplimiento_orientacion(self, theta, visible):
        if not visible or theta is None:
            return 0.0
        if self.th_lim <= self.th_ok:
            return 1.0
        return rampa(abs(theta), self.th_lim, self.th_ok)

    def cumplimiento_carril(self, e):
        if not self.usar_carril or e is None or math.isnan(e):
            return 1.0
        return rampa(abs(e), self.e_lim, self.e_ok)

    def potencial(self, d, e):
        phi = min(rampa(d, self.d_con, self.d_obj), rampa(d, self.d_perd, self.d_obj))
        if self.usar_carril and e is not None and not math.isnan(e):
            phi += rampa(abs(e), self.e_lim, 0.0)
        return phi

    def __call__(self, ant, d, e, theta, visible, contacto=False, fallo=False):
        """Recompensa del paso y su desglose.

        ant      (d, e) del paso anterior, o None en el primero
        d, e     separación (m) y error lateral (m) actuales
        theta    ángulo del guía según su caja (rad), None si no se ve
        """
        c_sep = self.cumplimiento_separacion(d)
        c_ori = self.cumplimiento_orientacion(theta, visible)
        c_car = self.cumplimiento_carril(e)
        tarea = 0.0 if fallo else c_sep * c_ori * c_car
        moldeado = 0.0
        if self.moldeado and ant is not None:
            phi_sig = 0.0 if fallo else self.potencial(d, e)
            moldeado = self.gamma * phi_sig - self.potencial(*ant)
        castigo = (self.valor_fallo if fallo else 0.0) + (self.valor_contacto if contacto else 0.0)
        total = tarea + moldeado + castigo
        return float(total), {'c_sep': c_sep, 'c_ori': c_ori, 'c_carril': c_car,
                              'r_tarea': tarea, 'r_moldeado': moldeado, 'r_castigo': castigo}


if __name__ == '__main__':
    import p3_comun
    R = Recompensa(p3_comun.cargar_perfil('perfil_sim.json'))
    print('Separación d (m)   C_sep   Phi_sep')
    for d in [0.15, 0.19, 0.22, 0.25, 0.35, 0.50, 0.60, 0.80, 1.0]:
        print('   {:5.3f}          {:4.2f}   {:4.2f}'.format(
            d, R.cumplimiento_separacion(d), R.potencial(d, float('nan'))))
    print('\nError lateral |e| (m)   C_carril   Phi_carril')
    for e in [0.0, 0.02, 0.045, 0.08, 0.12, 0.16, 0.19, 0.25]:
        print('   {:5.3f}               {:4.2f}       {:4.2f}'.format(
            e, R.cumplimiento_carril(e), R.potencial(0.0, e)))
    print('\nÁngulo |theta| (°)   C_ori   (fov/2 = {:.1f}°)'.format(math.degrees(R.th_lim)))
    for a in [0, 10, 15, 20, 25, 30]:
        print('   {:4.0f}           {:4.2f}'.format(a, R.cumplimiento_orientacion(math.radians(a), True)))
