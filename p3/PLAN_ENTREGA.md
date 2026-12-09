# P3: plan hasta la entrega

**Entrega:** domingo 13 de diciembre, 23:59. **Objetivo:** todo cerrado el viernes 11.
**Laboratorio (robot real):** miércoles 9 de 13:30 a 14:30 y jueves 10 de 16:00 a 17:00.

| Día | Qué | Duración |
|---|---|---|
| **Lun 7** | Calibrar en simulación, comprobar y **lanzar el entrenamiento** | 1,5 h + 12 h solo |
| **Mar 8** | Revisar el entrenamiento, evaluar en simulación, preparar el guía real y el material | 2–3 h |
| **Mié 9, lab** | Guía real, diagnóstico, evaluación **ANTES**, calibrar motores y guía, capturas del carril | 1 h |
| **Mié 9, tarde** | Ajustar los umbrales del carril real con las capturas (sin robot) | 1 h |
| **Jue 10, lab** | Calibrar el carril real, evaluación **DESPUÉS** y **vídeo** | 1 h |
| **Vie 11** | Métricas, figuras, memoria, declaración de IA y zip (a mano) | día |
| Sáb–Dom | Margen | |

**Tres tipos de terminal:**
- **T1, puente:** en el contenedor (`.\terminal.ps1`).
- **T2, ejecución:** en el contenedor. Siempre empieza con:
  ```bash
  cd /docker-ros/ws/ria-practicas/p3/codigo_fuente
  ```
- **T3, guía real:** PowerShell de **Windows**, **fuera** de Docker, sólo en el laboratorio:
  ```powershell
  cd ...\ria-practicas\p3\robot_guia\robot_guia
  ```

---

## Lunes 7 (hoy): calibración en simulación, comprobación y entrenamiento

### Paso 0. Arrancar (5 min)

**PowerShell** (en `...\pc-robobo_new\Windows`), una ventana para T1 y otra para T2:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\start.ps1
.\terminal.ps1
```

**RoboboSim:**
1. Abre el mundo **RoboboCity**, con el multiplicador de velocidad a 1,0.
2. Configura el guía en **C4** (Mode 3, velocidad 10-40) y pulsa **Apply**.
3. Deja la ventana **en primer plano**.

**T1:** si había un puente lanzado con `['blob']`, páralo con Ctrl-C y lanza éste:
```bash
ros2 run robobo_ros2 robobo_container --ros-args -p ip:=host.docker.internal -p modules:="['camera','object_recognition']"
```

**T2:**
```bash
cd /docker-ros/ws/ria-practicas/p3/codigo_fuente
ros2 topic hz /robobo/robot_0/smartphone/camera/image_raw
```
✅ Tiene que imprimir `average rate: ...`. Sal con Ctrl-C. Si no imprime nada, el puente no publica la cámara: revisa T1.

### Paso 1. Diagnóstico (2 min)
```bash
python3 p3_herramientas.py --diagnostico --guardar
```
Tiene que salir:
- ✅ `Guía según el perfil (objeto PATHFOLLOWROBOBO): ...` (ya está en el perfil).
- ✅ `Imágenes: N en 10.0 s -> X Hz` con N > 0, y una resolución.
- ✅ `etiqueta "<X>": ... veces`. Si no sale ninguna, el guía no estaba delante: espera a que pase por delante del seguidor y repite.

Abre `perfil_sim.json` y cambia:
```json
"etiquetas": ["<X>"],
```
Si el diagnóstico avisa de que las x/y se salen de `guia.resolucion_deteccion_px`, pon ahí la resolución que indique.

### Paso 2. Motores (1 min)
```bash
python3 p3_herramientas.py --calibrar-movimiento --guardar
```
✅ Imprime `factor_v = ...   factor_w = ...` y `Rumbo = ... (R = ...)` con R > 0,95.

### Paso 3. Línea central del anillo exterior (3–5 min)
```bash
python3 p3_herramientas.py --grabar-linea
```
Graba una vuelta del guía. ✅ Crea `p3_linea_central.npy` e imprime su longitud y la velocidad del guía.

### Paso 4. Tilt (2 min)
```bash
python3 p3_herramientas.py --barrido-tilt --guardar
```
✅ Imprime `Tilt recomendado: N°` y lo guarda en `perfil_sim.json`. **Copia ese mismo número** en `camara.tilt_deg` de `perfil_real.json`.

### Paso 5. Carril: imágenes y revisión (5–15 min)
```bash
python3 p3_herramientas.py --capturar --colocar 60
python3 p3_carril.py --carpeta capturas/sim_<fecha> --perfil perfil_sim.json
```
La primera orden imprime el nombre exacto de la carpeta. Abre `capturas/sim_<fecha>/carril/*.png`: el rojo es la máscara y el verde/amarillo, el centro estimado.
- ✅ Validez media ≥ 0,6 y el centro dentro del carril: sigue al paso 6.
- ❌ Si no, ajusta `carril.umbrales_hsv` (más permisivo: baja `v` mínima o sube `s` máxima del blanco) o `carril.roi.y_ini_frac`, y repite **sólo** `p3_carril.py`.

### Paso 6. Carril: ancho y desplazamiento (3 min)
```bash
python3 p3_herramientas.py --calibrar-carril --guardar
```
✅ Imprime el ancho medido y una correlación entre el desplazamiento percibido y el real cercana a 1 en valor absoluto (> 0,9).

### Paso 7. Guía: distancia y campo de visión (3 min)
```bash
python3 p3_herramientas.py --calibrar-guia --guardar
```
✅ Imprime `d = k · tamano^(-p)   error RMS ...`, con RMS < 0,05 m, y el campo de visión. Si el RMS es mayor, repítelo.

### Paso 8. Comprobación (5 min)
```bash
python3 p3_entrenar.py --comprobar
```
- ✅ Termina sin errores (pasa `check_env`).
- ✅ En las líneas de los pasos, `sep` (real) y `d^` (estimada) se parecen.
- ✅ `car` (validez del carril) es alta con el seguidor en el carril.
- ✅ No aparece `PARADA` sin motivo.

**Si algo de esto falla, no entrenes: pásame la salida.**

### Paso 9. Línea base aleatoria (10 min)
```bash
python3 p3_entrenar.py --aleatorio --episodios 10 --etiqueta C4
```
✅ Diez líneas `episodio N: ... pasos, R = ..., <causa>`. Es la referencia de las curvas de aprendizaje.

### Paso 10. Lanzar el entrenamiento

**PowerShell de Windows** (para que el equipo no se duerma; si se suspende, RoboboSim se congela):
```powershell
powercfg /change standby-timeout-ac 0
powercfg /change monitor-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
```
Antes de lanzarlo:
- Quita el salvapantallas, no bloquees la sesión y deja el portátil enchufado.
- Comprueba que el guía está en C4 con Apply.
- **Haz clic en la ventana de RoboboSim** y no la tapes.

**T2:**
```bash
python3 p3_entrenar.py --entrenar --etiqueta C4 --semilla 0 --pasos 120000
```
✅ Imprime `Entrenando SAC hasta 120000 pasos ...` y empiezan las tablas de SB3.

A los 20–30 min, abre otra terminal del contenedor y comprueba que avanza:
```bash
cd /docker-ros/ws/ria-practicas/p3/codigo_fuente
cat p3_runs/sac_C4_s0/estado.json; tail -n 5 p3_runs/sac_C4_s0/monitor.csv
```
`estado.json` aparece con el primer guardado.

**Si se corta:** relanza el puente si hace falta y continúa desde el último checkpoint:
```bash
python3 p3_entrenar.py --entrenar --etiqueta C4 --semilla 0 --reanudar
```

---

## Martes 8: revisar, evaluar en simulación y preparar el laboratorio

```bash
cat p3_runs/sac_C4_s0/estado.json
python3 p3_figuras.py curvas --run p3_runs/sac_C4_s0 --aleatoria p3_runs/aleatoria_C4
```

**Evaluación en simulación.** Antes de cada orden, cambia el guía en RoboboSim (con Apply):

| Configuración | Guía en RoboboSim |
|---|---|
| C1 | Mode 1, 10-10 |
| C2 | Mode 1, 10-40 |
| C3 | Mode 2, 10-40 |
| C4 | Mode 3, 10-40 |

```bash
python3 p3_entrenar.py --evaluar --modelo p3_runs/sac_C4_s0 --configuracion C4 --episodios 5
python3 p3_entrenar.py --evaluar --modelo aleatoria          --configuracion C4 --episodios 3
python3 p3_entrenar.py --evaluar --modelo p3_runs/sac_C4_s0 --configuracion C1 --episodios 2
python3 p3_entrenar.py --evaluar --modelo p3_runs/sac_C4_s0 --configuracion C2 --episodios 2
python3 p3_entrenar.py --evaluar --modelo p3_runs/sac_C4_s0 --configuracion C3 --episodios 2
python3 p3_metricas.py "p3_eval/*_sim*.csv" --csv p3_eval/tabla_sim.csv
python3 p3_figuras.py series    --csv p3_eval/<un CSV de C4>.csv --episodio 1
python3 p3_figuras.py recorrido --csv p3_eval/<un CSV de C4>.csv --episodio 1
```

**Opcional: estudio del pan** (apartado 2.3; si no, se justifica en la memoria por qué no se incluye).
1. Copia `perfil_sim.json` a `perfil_sim_pan.json` y pon `politica.accion.pan.activo = true`.
2. Entrénalo con la orden de abajo. **Tiene que haber terminado antes del miércoles a las 13:30.**
   ```bash
   python3 p3_entrenar.py --entrenar --perfil perfil_sim_pan.json --etiqueta C4pan --semilla 0 --pasos 60000
   ```

**Preparar el guía real** (PowerShell de Windows, fuera de Docker). Se hace hoy y no en el laboratorio:
```powershell
pip install robobopy robobopy-videostream opencv-python numpy
cd ...\ria-practicas\p3\robot_guia\robot_guia
python guia_robobo.py --simulado --perfil C4 --duracion 10
```
✅ Imprime unas líneas `... m/s · líneas ID · error ...` sin robot. Así se sabe que el script funciona en el portátil.

Ahora mismo, en tu Python de Windows, faltan `robobopy` y `robobopy_videostream`.

**Copias de seguridad:**
- Haz commit de `perfil_sim.json`, `perfil_real.json` y `calibracion/`.
- Copia aparte (USB o nube) `codigo_fuente/p3_runs/sac_C4_s0/`. Git ignora los `.zip`, así que el modelo no se sube.

**Material para el laboratorio:**
- cinta métrica y cinta de carrocero;
- un móvil para grabar;
- el portátil cargado.

En el aula tenéis que apuntar **dos IP**: la del Robobo guía (el ROB-7BX con el HUAWEI del profesor) y la del vuestro (el seguidor).

---

## Miércoles 9, laboratorio (13:30–14:30)

Sin RoboboSim. El portátil y los dos robots tienen que estar en la **misma wifi**.

**T1, puente del seguidor:**
```bash
ros2 run robobo_ros2 robobo_container --ros-args -p ip:=<IP_SEGUIDOR> -p modules:="['camera','object_recognition']"
```

**T3, comprobar el guía real.** Colócalo centrado y alineado al principio de la recta pegada a la mesa del profesor (junto al césped), en el carril exterior:
```powershell
python guia_robobo.py --ip <IP_GUIA> --comprobar
```
- ✅ Termina con `todo en orden`.
- Si avisa de que la referencia se ha movido, con el robot igual de centrado:
  ```powershell
  python guia_robobo.py --ip <IP_GUIA> --recentrar
  ```
- **No toquéis** su JSON salvo lo que dicen las instrucciones del profesor.

**Cómo es un recorrido real:**
1. El guía, en su posición de salida.
2. El seguidor detrás, a unos 0,35 m, en el mismo carril.
3. En T2 se pulsa Enter (arranca el seguidor).
4. Enseguida, en T3:
   ```powershell
   python guia_robobo.py --ip <IP_GUIA> --perfil C4 --duracion 120 --semilla <S>
   ```
5. Uno anota los eventos en T2 y otro vigila los robots.
6. Cuando el guía termina sus 120 s sin que haya habido intervención, se pulsa `v` (recorrido completado).

Usad las **semillas 1, 2 y 3** en los tres recorridos del ANTES y **las mismas** en el DESPUÉS: así el guía hace exactamente las mismas velocidades y paradas, y la comparación es justa.

| Tecla en T2 (+ Enter) | Evento |
|---|---|
| `v` | recorrido completado (fin de los 120 s del guía, sin intervención) |
| `i` | intervención (termina el recorrido) |
| `c` | contacto |
| `s` | salida del carril |
| `p` | parada del guía superada |
| `f` | parada del guía fallida |
| `x` | terminar la evaluación |

**Horario:**

| Hora | Qué | Orden (T2 salvo que se diga) |
|---|---|---|
| 13:30 | Arrancar todo y comprobar el guía (T3) | ver arriba |
| 13:35 | Diagnóstico del seguidor, con el guía delante | `python3 p3_herramientas.py --diagnostico --perfil perfil_real.json --guardar` |
| 13:40 | Ajustes de conexión en `perfil_real.json` | ver abajo |
| 13:42 | Copia del perfil sin ajustar | `cp perfil_real.json perfil_real_antes.json` |
| 13:43 | **ANTES**: 3 recorridos en C4, semillas 1, 2 y 3 | `python3 p3_entrenar.py --evaluar --perfil perfil_real_antes.json --modelo p3_runs/sac_C4_s0 --configuracion C4 --episodios 3 --etiqueta antes` |
| 14:00 | Motores (recta y giro) | `python3 p3_herramientas.py --calibrar-movimiento --perfil perfil_real.json --segundos 5 --guardar` |
| 14:10 | Guía a distancias conocidas (el guía, quieto) | `python3 p3_herramientas.py --calibrar-guia --perfil perfil_real.json --distancias 0.25,0.35,0.5 --guardar` |
| 14:20 | Capturas del carril real | `python3 p3_herramientas.py --capturar --perfil perfil_real.json --segundos 90 --cada 0.5` |

**Ajustes de conexión (13:40).** En `perfil_real.json`:
- `guia.etiquetas`: la etiqueta con la que el modelo preentrenado ve al guía;
- `guia.resolucion_deteccion_px`, si el diagnóstico avisa.

Con el guía a unos 5 cm del frontal del seguidor, apunta la lectura máxima del IR que imprime el diagnóstico y ponla en `ir.saturacion`.

Esto es conexión y no adaptación: por eso va **antes** de copiar el perfil del ANTES.

**Motores:**
- La recta necesita unos 0,8 m libres. Marca la salida con cinta y mide lo recorrido.
- En el giro, marca hacia dónde mira el robot al empezar y cuenta los grados (sumando las vueltas completas).

**Guía:** colócalo centrado a 0,25, 0,35 y 0,50 m, medidos **centro a centro**, cuando lo pida.

**Capturas:** mueve el seguidor a mano por el carril: centrado, desplazado a cada lado, en curvas y con el guía delante.

**Iluminación:** apunta cómo estaba (luces y persianas). El jueves tiene que ser **la misma**.

**Al salir:**
- Haz commit de `perfil_real.json`, `perfil_real_antes.json`, `p3_eval/` y `calibracion/`.
- Copia aparte `capturas/real_*`: git ignora `capturas/`.

## Miércoles 9, tarde (sin robot)

```bash
python3 p3_carril.py --carpeta capturas/real_<fecha> --perfil perfil_real.json
```
Ajusta `carril.umbrales_hsv` y `carril.roi` de `perfil_real.json` hasta que la validez media sea alta y el centro caiga en el centro del carril real. Repite la orden cada vez.

**Referencia útil:** el guía del profesor detecta las líneas blancas con brillo > 170 y saturación < 70, igual que nuestro umbral blanco. Ojo con el **suelo claro** de la sala, por fuera de las curvas: él lo elimina por grosor. Si en nuestras capturas el suelo sale en rojo en la máscara, baja `carril.roi.x_fin_frac` o sube el brillo mínimo.

No toques `escala_angulo_rad`, `escala_curvatura` ni `fila_adelantada_frac`: son del contrato con el modelo.

---

## Jueves 10, laboratorio (16:00–17:00)

Mismo arranque y el mismo puente que el miércoles. Lo primero, `--comprobar` del guía en T3. La **misma iluminación** que el miércoles.

| Hora | Qué | Orden (T2) |
|---|---|---|
| 16:00 | Arrancar, comprobar el guía (T3) y la conexión | `python3 p3_herramientas.py --diagnostico --perfil perfil_real.json` (**sin** `--guardar`) |
| 16:05 | Ancho y desplazamiento del carril real | `python3 p3_herramientas.py --calibrar-carril --perfil perfil_real.json --guardar` |
| 16:15 | **DESPUÉS**: 3 recorridos en C4, semillas 1, 2 y 3, **con el vídeo grabando** | `python3 p3_entrenar.py --evaluar --perfil perfil_real.json --modelo p3_runs/sac_C4_s0 --configuracion C4 --episodios 3 --etiqueta despues` |
| 16:40 | Más vídeo si hace falta (Ctrl-C para parar) | `python3 p3_entrenar.py --ejecutar --perfil perfil_real.json --modelo p3_runs/sac_C4_s0` y en T3 `python guia_robobo.py --ip <IP_GUIA> --perfil C4 --duracion 180` |

- **Carril:** coloca el seguidor centrado y luego desplazado lo que pida.
- **Vídeo:** tienen que verse las **variaciones de velocidad y las paradas del guía**. Usad la configuración C4.
- **Al salir:** haz commit de `perfil_real.json`, `p3_eval/` y `calibracion/`, y pasa el vídeo a `p3/videos/`.

---

## Viernes 11: resultados, memoria y entrega

```bash
python3 p3_metricas.py "p3_eval/*_real_*.csv" --por etiqueta --csv calibracion/tabla_reality_gap.csv
python3 p3_figuras.py comparacion  --csv "p3_eval/*_real_*.csv" --por etiqueta
python3 p3_figuras.py calib-guia   --csv calibracion/guia_sim.csv calibracion/guia_real.csv
python3 p3_figuras.py calib-carril --csv calibracion/carril_sim.csv calibracion/carril_real.csv
python3 p3_figuras.py tilt         --csv calibracion/barrido_tilt_sim.csv
```
- **Memoria:** [memoria/memoria_borrador.md](memoria/memoria_borrador.md). Rellenad los `[[...]]`, interpretad cada figura, pasadla a Word (Calibri 11, justificado, máximo 6 páginas) y exportadla a PDF.
- **Declaración de IA:** [Declaracion_IA/declaracion_ia_borrador.md](Declaracion_IA/declaracion_ia_borrador.md), en la plantilla, una página, en PDF.

**El zip, a mano** (apartado 6). Comprobad cada punto:
- [ ] Memoria en PDF (6.1).
- [ ] Declaración de uso de IA en PDF (6.5).
- [ ] Vídeo del robot real siguiendo al guía, con cambios de velocidad y paradas (6.1, punto 8).
- [ ] Código: `codigo_fuente/*.py` y `README.md` (6.2).
- [ ] Perfiles: `perfil_sim.json`, `perfil_real.json` y `perfil_real_antes.json` (6.2 y 3.3).
- [ ] `p3_linea_central.npy`, que necesita el perfil de simulación.
- [ ] Modelo SAC: `p3_runs/sac_C4_s0/modelo.zip`, con `meta.json`, `perfil.json` y `estado.json` (6.4).
- [ ] Registros de entrenamiento: `p3_runs/sac_C4_s0/monitor.csv`, `pasos.csv` y `p3_runs/aleatoria_C4/` (6.4).
- [ ] Registros de evaluación: `p3_eval/*.csv`, de simulación, real ANTES y real DESPUÉS (6.4).
- [ ] `calibracion/`: CSV e imágenes, y `figuras/`.
- [ ] **No** incluir `checkpoints/`, búferes (`*_buffer.pkl`), `tb_*`, `capturas/` ni `__pycache__/`.
- [ ] Si hubo modelo con pan o reentrenado, va aparte y con su nombre (6.4).

## Si algo falla en el laboratorio

| Síntoma | Qué hacer |
|---|---|
| El guía no conecta (T3) | IP de la app del guía, la app abierta y la misma wifi. |
| El guía escribe `SIN CARRIL` | `--comprobar` y mira `deteccion.png`. Si no basta, `--recentrar` en la recta de salida. Si sigue, avisa al profesor. |
| La batería de una base está por debajo del 20 % | Cárgala: los motores pierden fuerza y las calibraciones no valen. |
| `No llegan imágenes` (T2) | Puente con `camera`, IP del seguidor correcta y la app del Robobo abierta. |
| Ninguna detección del guía | `guia.etiquetas` vacía o mal escrita, o el guía demasiado lejos; mira `calibracion/diagnostico_real.png`. |
| El seguidor no se mueve | Si sale `PARADA` (sin carril y sin guía), lo primero son los umbrales del carril. |
| `El perfil no es compatible con el modelo` | Se ha tocado algo del contrato (normalización, acción o escalas del carril). Deshazlo; `--forzar` sólo para probar. |
