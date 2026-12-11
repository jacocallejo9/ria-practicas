# Calibración del robot real desde cero

Para calibrar solo hacen falta **T1 + T2** y el seguidor conectado. El guía tiene que estar **con su móvil puesto**, colocado a mano y sin conexión: la caja del detector incluye el móvil y la calibración de distancia depende de ello. **T3** (el guía conduciendo) solo se usa al final, en la prueba con el modelo.

- **T1 y T2:** terminales del contenedor (`.\start.ps1` y luego `.\terminal.ps1` en `pc-robobo_new\pc-robobo_new\Windows`).
- **T3:** PowerShell de Windows, fuera de Docker.
- **T2** siempre desde `/docker-ros/ws/ria-practicas/p3/codigo_fuente`.

---

## 0. Preparación

- Batería del seguidor por encima del 20 %, móvil del seguidor sin bloqueo automático y la **misma iluminación** que en la demostración.
- Cinta métrica y cinta de carrocero.

**T1** (contenedor):
```bash
ros2 run robobo_ros2 robobo_container --ros-args -p ip:=<IP_SEGUIDOR> -p modules:="['camera','object_recognition']"
```

**T2** (contenedor):
```bash
cd /docker-ros/ws/ria-practicas/p3/codigo_fuente
ros2 topic hz /robobo/robot_0/smartphone/camera/image_raw     # "average rate" → Ctrl-C
cp perfil_real.json perfil_real_backup.json
```

---

## 1. Diagnóstico de conexión (T2)

Guía a unos 0,4 m delante del seguidor y **claramente a su derecha**:
```bash
python3 p3_herramientas.py --diagnostico --perfil perfil_real.json --guardar
```

Comprueba lo siguiente y, si algo no cuadra, corrígelo en `perfil_real.json`:
- **Imágenes N > 0.** La resolución y los Hz se guardan solos.
- **Etiqueta detectada:** tiene que coincidir con `guia.etiquetas`.
- **Si aparece el aviso `*** ... por encima de`:** pon la resolución medida en `guia.resolucion_deteccion_px`.
- **`calibracion/diagnostico_real.png`:** si el rótulo ROB-7CG se lee al revés, `camara.espejo: true`.
- **`calibracion/diagnostico_real_caja.png`:** la caja verde tiene que caer encima del guía. Si cae en el lado contrario, añade `"espejo_caja": false` dentro de `"guia"` y repite.

## 2. Carril (T2)

**a) Capturas.** Durante 90 s mueve el seguidor a mano: centrado, desplazado a izquierda y derecha, en rectas y en curvas, con el guía delante a varias distancias.
```bash
python3 p3_herramientas.py --capturar --perfil perfil_real.json --segundos 90 --cada 0.5
```
Apunta la carpeta `capturas/real_...` que imprime.

**b) Umbrales de color:**
```bash
python3 p3_carril.py --carpeta capturas/real_XXXX --perfil perfil_real.json
```
Solo tienen que marcarse las líneas blancas:
- si se marca la pared de madera, baja el máximo de `s` en `carril.umbrales_hsv` (ahora 30);
- si se pierden trozos de línea, sube ese máximo o baja el mínimo de `v`.

Repite hasta que esté bien.

**c) Ancho del carril:**
```bash
python3 p3_herramientas.py --calibrar-carril --perfil perfil_real.json --posiciones 4 --guardar
```
1. 4 veces: robot centrado y recto en el carril exterior, y Enter.
2. Desplazamientos: `0.05`, `-0.05`, `0.03`, `-0.03` (positivo es hacia el interior).
3. Una línea vacía termina.

**Comprobación de signo (imprescindible):** con el robot mirando en el sentido en que circula el guía, desplázalo unos 5 cm **hacia su derecha**, vista desde detrás. El `desplazamiento percibido` tiene que salir **negativo**: el centro del carril queda a su izquierda. Si sale positivo, la imagen está en espejo al revés: cambia `camara.espejo`.

En el simulador, el robot circula con el interior a su derecha: + hacia el interior da negativo, unas −9 por metro. Si en el aula circula en sentido contrario, + hacia el interior dará positivo, y eso está bien.

## 3. Motores (T2)

```bash
python3 p3_herramientas.py --calibrar-movimiento --perfil perfil_real.json --segundos 5 --guardar
```
- **Recta:** deja unos 0,8 m libres, marca la salida con cinta y escribe los metros recorridos.
- **Giro:** marca hacia dónde mira al empezar y escribe los grados totales, sumando las vueltas completas.

Imprime y guarda `factor_v` y `factor_w`.

## 4. Distancia al guía (T2)

```bash
python3 p3_herramientas.py --calibrar-guia --perfil perfil_real.json --distancias 0.25,0.35,0.5 --guardar
```
Guía quieto y centrado, distancia medida de **centro a centro**. El error RMS tiene que salir de pocos mm. Si sale `Muy pocas detecciones`, vuelve al paso 1.

## 5. IR (T2), solo comprobar

El IR solo es una entrada de la política (`ir_frontal`). La parada por IR está desactivada (`ir_parada = 0`).

Guía a unos 5 cm del frontal del seguidor:
```bash
python3 p3_herramientas.py --diagnostico --perfil perfil_real.json
```
Comprueba que sale `IR: [...]` con números y no `None`. **Deja `ir.saturacion` en 165000.**

En el entrenamiento, `ir_frontal` estaba casi siempre entre 0,13 y 0,30 (p99 0,42). Con 165000, las lecturas reales sin nada delante (3–21) dan 0,12–0,26 y con el guía a 5 cm (≈158) dan 0,42. Es decir, la entrada cae en el mismo rango. Si pusieras la saturación en ≈158, sin nada delante ya saldría 0,3–0,6 y con el guía cerca saturaría a 1, valores que el modelo casi no vio al entrenar.

## 6. Comprobación final (T2)

```bash
python3 p3_herramientas.py --diagnostico --perfil perfil_real.json
diff perfil_real_backup.json perfil_real.json
```
Revisa que `calibracion/diagnostico_real_carril.png` marca el carril y que la caja del guía cae encima del guía.

---

## 7. Prueba con el modelo (ahora sí con T3)

**T3** (PowerShell de Windows), con el guía centrado en su salida:
```powershell
cd "C:\Users\jacoc\OneDrive\Desktop\QUINTO_IA\PRIMER CUATRI\RIA\PRACTICA\ria-practicas\p3\robot_guia\robot_guia"
python guia_robobo.py --ip <IP_GUIA> --comprobar        # tiene que terminar con "todo en orden"
```
Si avisa de que la referencia se ha movido: `python guia_robobo.py --ip <IP_GUIA> --recentrar`, con el guía bien centrado.

**T2:** seguidor detrás del guía, a unos 0,35 m:
```bash
python3 p3_entrenar.py --evaluar --perfil perfil_real.json --modelo p3_runs/sac_C4_s0 --configuracion C4 --episodios 3 --etiqueta despues
```

**T3**, justo después de pulsar Enter en T2:
```powershell
python guia_robobo.py --ip <IP_GUIA> --perfil C4 --duracion 120 --semilla 1      # luego 2 y 3
```

Durante el recorrido, anota en T2 con la tecla y Enter:

| Tecla | Cuándo |
|---|---|
| `c` | contacto con el guía |
| `s` | sale del carril |
| `p` | el guía para y el seguidor también |
| `f` | el guía para y el seguidor no |
| `v` | fin del recorrido sin intervención |
| `i` | hay que coger el robot (también cierra el recorrido) |

**Nunca Ctrl-C en T2.** En T3 sí se puede usar para parar el guía.

Si solo quieres verlo funcionar sin registrar la evaluación, usa en T2 `python3 p3_entrenar.py --ejecutar --perfil perfil_real.json --modelo p3_runs/sac_C4_s0`.

---

## Ojo

- **No toques** `politica.normalizacion` ni `politica.accion`, salvo `factor_v` y `factor_w`. Si cambian, el modelo no carga.
- **Al terminar**, haz commit de `perfil_real.json`, `p3_eval/` y `calibracion/`. Las carpetas `capturas/` cópialas aparte, porque git no las guarda.
