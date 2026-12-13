# Práctica 3: seguimiento autónomo del guía en RoboboCity

Jacobo Callejo Iribarren · Francisco Novo Rego

El Robobo seguidor aprende con SAC (Stable-Baselines3) a seguir al Robobo guía por el anillo exterior de RoboboCity. Percibe el guía con `detected_object` y el carril con `camera/image_raw` y OpenCV. Se entrena en RoboboSim y se transfiere al robot real **sin cambiar el código**: sólo se cambia de perfil (`perfil_sim.json` o `perfil_real.json`).

## Archivos

| Archivo | Contenido | Apartado del enunciado |
|---|---|---|
| `perfil_sim.json`, `perfil_real.json` | Todos los parámetros ajustables, con su unidad en el nombre (`_m`, `_s`, `_ms`, `_rads`, `_deg`, `_hz`, `_px`, `_frac`). Lo marcado **PROVISIONAL** se mide con las herramientas. | 2.4 |
| `p3_carril.py` | Detector de carril con OpenCV y su redescripción (validez, desplazamiento, ángulo y curvatura). Su `main` ajusta los umbrales sobre capturas, sin ROS. | 2.1 |
| `p3_guia.py` | Percepción del guía a partir de `detected_object`: filtrado, caducidad de las detecciones, y visible, x, distancia y su derivada. | 2.2 |
| `p3_observacion.py` | La observación normalizada: qué ve la red y en qué orden (13 componentes, 14 con pan). | 2.3 |
| `p3_env.py` | Entorno Gymnasium, el mismo para simulación y real. Incluye la parada operativa, la aleatorización de dominio y el registro por paso. | 2.3, 3.2 |
| `p3_recompensa.py` | Recompensa. Sólo usa la verdad del terreno del simulador. | 3.2 |
| `p3_robot.py` | Interfaz ROS 2 con el Robobo (cámara, detector, IR, cmd_vel, pan/tilt). | — |
| `p3_simulador.py` | Conexión directa con RoboboSim: posiciones, reinicio y colocación. Sólo en simulación. | — |
| `p3_entrenar.py` | Entrenar (con reanudación), evaluar, ejecutar, línea base aleatoria y comprobación. | 3.2, 3.3 |
| `p3_herramientas.py` | Diagnóstico y calibraciones (movimiento, guía, carril, tilt), línea central y capturas. | 3.1, 3.3 |
| `p3_registro.py` | CSV por paso con todo lo que pide el 6.4, y anotación de eventos por teclado en el real. | 6.4 |
| `p3_metricas.py` | Métricas del apartado 4 (recorridos sin intervención, salidas de carril, contactos, paradas superadas), también antes y después del ajuste. | 4 |
| `p3_figuras.py` | Figuras de la memoria a partir de los registros. | 6.1 |
| `p3_figuras_memoria.py` | Reality gap del robot real por fase de ajuste (tabla `calibracion/tabla_reality_gap_fases.csv` y figura), serie temporal de un recorrido real y distancia estimada frente a la real en simulación. | 3.3, 6.1 |
| `p3_comun.py` | Perfiles, contrato de la política y geometría de la línea central. | — |

Lo que se genera al usarlo:
- `p3_runs/<run>/` guarda cada entrenamiento.
- `p3_eval/` guarda las evaluaciones.
- `calibracion/` guarda los CSV y las imágenes de las calibraciones.
- `capturas/` guarda las imágenes para ajustar el carril.
- `figuras/` guarda las figuras.

## Puesta en marcha

1. En **Windows**, abre RoboboSim con el mundo **RoboboCity** y el multiplicador de velocidad a 1,0. Configura el guía en **C4** (en la P2 era *Mode 3, velocidad 10-40*), pulsa *Apply* y deja **la ventana de RoboboSim en primer plano**: sin el foco, la física se congela.
2. En **PowerShell**, dentro de `pc-robobo_new\Windows`, ejecuta `docker compose start` y luego `.\terminal.ps1` (una vez por cada terminal).
3. En la **terminal del puente**, lanza el puente con la cámara y el reconocimiento de objetos (ya no se usa el módulo de blobs):
   ```bash
   ros2 run robobo_ros2 robobo_container --ros-args -p ip:=host.docker.internal -p modules:="['camera','object_recognition']"
   ```
   En el robot real, `-p ip:=<IP del móvil>`. Si se cierra o se reabre RoboboSim, hay que relanzar el puente.
4. En la **terminal de ejecución**, haz `cd /docker-ros/ws/ria-practicas/p3/codigo_fuente`.

Ninguna orden necesita `--perfil` en simulación, porque `perfil_sim.json` es el perfil por defecto. Para el robot real se añade `--perfil perfil_real.json`.

## 1. Antes de entrenar: calibración en simulación (una vez)

Hay que hacerla **antes del primer entrenamiento**: la observación depende de estos valores. Cada paso dice qué escribe en el perfil.

```bash
# 1. ¿Llega todo? Mide la resolución y la frecuencia de la cámara, y lista las etiquetas
#    del detector y los robots y objetos de la escena.
python3 p3_herramientas.py --diagnostico --guardar
```
Con lo que imprime, ajusta a mano en `perfil_sim.json`:
- `simulador.guia`: `{"tipo": "robot", "id": 1}` o `{"tipo": "objeto", "id": "<NOMBRE>"}`, según las listas.
- `guia.etiquetas`: por ejemplo `["robobo"]`. Si no se pone, vale cualquier objeto detectado.
- `guia.resolucion_deteccion_px`: el diagnóstico avisa si las x/y de las detecciones se salen de ella.

```bash
# 2. Velocidad real frente a la pedida (factor_v, factor_w) y convención de rumbo
python3 p3_herramientas.py --calibrar-movimiento --guardar
# 3. Línea central del anillo exterior (trayectoria del guía) y velocidad del guía
python3 p3_herramientas.py --grabar-linea
# 4. Tilt: carril frente a guía. Recomienda uno y, con --guardar, lo escribe en camara.tilt_deg
#    (cópialo también al otro perfil: tiene que ser el mismo en los dos).
python3 p3_herramientas.py --barrido-tilt --guardar
# 5. Umbrales del carril: captura imágenes variadas y revisa la detección (también desde Windows)
python3 p3_herramientas.py --capturar --colocar 60
python3 p3_carril.py --carpeta capturas/sim_<fecha> --perfil perfil_sim.json
#    Abre capturas/sim_<fecha>/carril/*.png: rojo = máscara, verde/amarillo = centro estimado.
#    Ajusta carril.umbrales_hsv y carril.roi hasta que la validez media sea alta.
# 6. Ancho del carril en la imagen, geometría real del carril y desplazamiento percibido frente al real
python3 p3_herramientas.py --calibrar-carril --guardar
# 7. Distancia frente al tamaño aparente del guía (k, p) y campo de visión
python3 p3_herramientas.py --calibrar-guia --guardar
# 8. Comprobación del entorno (check_env y pasos al azar con todo impreso)
python3 p3_entrenar.py --comprobar
# 9. Línea base aleatoria (referencia de las curvas)
python3 p3_entrenar.py --aleatorio --episodios 10 --etiqueta C4
```

En el paso 8, revisa en cada línea que `sep` (separación real) y `d^` (distancia estimada) se parecen, que `car` (validez del carril) es alta con el robot en el carril, y que no aparece `PARADA` sin motivo. Con el guía parado y el seguidor pegado a él, la `sep` que se imprime es el valor de `simulador.protocolo.contacto_m`.

## 2. Entrenar

Igual que en la P1 y la P2: el puente sigue lanzado en su terminal y el entrenamiento se lanza con `python3` en la terminal de ejecución.
```bash
python3 p3_entrenar.py --entrenar --etiqueta C4 --semilla 0 --pasos 120000
```
- Cada paso dura unos 0,35 s (unos 10 000 pasos por hora): 120 000 pasos son unas 12 h. No hace falta hacerlo de una vez.
- Cada `checkpoint_cada` pasos se guardan el modelo y el búfer de repetición en `p3_runs/sac_C4_s0/checkpoints/`.
- **Ctrl-C** para el entrenamiento y guarda el modelo. Si se cae el puente o RoboboSim, también se guarda lo que se pueda y el programa sale con código 3.
- **Para continuar** (equivale al `--continuar` de la P1, pero también recupera el búfer): relanza el puente si se había caído y repite la orden con `--reanudar`. Con `--pasos N` mayor se amplía el objetivo:
  ```bash
  python3 p3_entrenar.py --entrenar --etiqueta C4 --semilla 0 --reanudar
  ```
- Si la parada temprana está activa en el perfil, `--sin-parada` la desactiva para ese entrenamiento.

**Entrenamientos largos.** Si Windows se suspende, apaga la pantalla o bloquea la sesión, RoboboSim se congela (el entorno avisa y espera). Mientras se entrena:
```powershell
powercfg /change standby-timeout-ac 0
powercfg /change monitor-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
```
Quita el salvapantallas, no bloquees la sesión (Win+L), deja el portátil enchufado, comprueba que el guía está en C4 con *Apply* y deja **la ventana de RoboboSim en primer plano**. Al terminar, vuelve a poner los valores de antes (por ejemplo `powercfg /change monitor-timeout-ac 10`).

**Ver cómo va:**
```bash
cat p3_runs/sac_C4_s0/estado.json            # pasos hechos / objetivo / terminado
python3 p3_figuras.py curvas --run p3_runs/sac_C4_s0 --aleatoria p3_runs/aleatoria_C4
```

## 3. Evaluar en simulación (protocolo C4)

```bash
python3 p3_entrenar.py --evaluar --modelo p3_runs/sac_C4_s0 --configuracion C4 --episodios 5
python3 p3_entrenar.py --evaluar --modelo p3_runs/sac_C4_s0/checkpoints/modelo_60000_steps.zip --configuracion C4 --episodios 3
python3 p3_entrenar.py --evaluar --modelo aleatoria --configuracion C4 --episodios 3
python3 p3_metricas.py "p3_eval/*_sim*.csv"
python3 p3_figuras.py series --csv p3_eval/<archivo>.csv --episodio 1
python3 p3_figuras.py recorrido --csv p3_eval/<archivo>.csv --episodio 1
```
Cada recorrido empieza reiniciando la escena. Termina al completar la vuelta (recorrido sin intervención), por una intervención (guía perdido, fuera de la calzada, adelantamiento o atasco) o por tiempo. Los contactos se cuentan, pero no terminan el recorrido.

## 4. Robot real y reality gap

Se evalúa el mismo modelo **antes** y **después** de reducir el reality gap, siempre con la **misma iluminación** (enunciado 3.3). Las calibraciones con `--guardar` sobrescriben `perfil_real.json`, así que el orden importa:

```bash
# a) Conexión: etiquetas del modelo preentrenado, resolución y frecuencia. No es adaptación.
python3 p3_herramientas.py --diagnostico --perfil perfil_real.json --guardar
#    (pon a mano guia.etiquetas y guia.resolucion_deteccion_px)

# b) ANTES: el perfil real con los valores de simulación (sin ajustar)
cp perfil_real.json perfil_real_antes.json
python3 p3_entrenar.py --evaluar --perfil perfil_real_antes.json --modelo p3_runs/sac_C4_s0 --configuracion C4 --episodios 3 --etiqueta antes

# c) Ajuste: calibraciones en el aula
python3 p3_herramientas.py --calibrar-movimiento --perfil perfil_real.json --guardar      # pide la distancia y el ángulo medidos
python3 p3_herramientas.py --capturar --perfil perfil_real.json --segundos 60            # mueve el robot a mano por el carril
python3 p3_carril.py --carpeta capturas/real_<fecha> --perfil perfil_real.json           # ajusta los umbrales HSV del aula
python3 p3_herramientas.py --calibrar-carril --perfil perfil_real.json --guardar
python3 p3_herramientas.py --calibrar-guia --perfil perfil_real.json --distancias 0.25,0.35,0.5 --guardar

# d) DESPUÉS, y la comparación con las mismas métricas
python3 p3_entrenar.py --evaluar --perfil perfil_real.json --modelo p3_runs/sac_C4_s0 --configuracion C4 --episodios 3 --etiqueta despues
python3 p3_metricas.py "p3_eval/*_real_*.csv" --por etiqueta --csv calibracion/tabla_reality_gap.csv
python3 p3_figuras.py comparacion --csv "p3_eval/*_real_*.csv" --por etiqueta
```
Si además se reentrena con más aleatorización de dominio a la vista de las medidas, ese modelo se evalúa igual con otra etiqueta y se entrega aparte.
Durante cada recorrido real, el operador anota los eventos escribiendo la letra y pulsando Enter:

| Tecla | Evento |
|---|---|
| `v` | vuelta completada (termina el recorrido) |
| `i` | intervención (termina el recorrido) |
| `c` | contacto |
| `s` | salida del carril |
| `p` | parada del guía superada |
| `f` | parada del guía fallida |
| `x` | terminar la evaluación |

Para los vídeos: `python3 p3_entrenar.py --ejecutar --perfil perfil_real.json --modelo p3_runs/sac_C4_s0`. Este modo también deja el registro en `p3_eval/`.

El programa **comprueba que el perfil es compatible con el modelo**. La normalización, los límites de la acción, el pan y las escalas del carril tienen que ser iguales. Lo que cambia entre mundos son los umbrales, la ROI, el ancho del carril, k y p del guía, `factor_v` y `factor_w`.

## 5. Figuras de calibración (memoria)

```bash
python3 p3_figuras.py calib-guia   --csv calibracion/guia_sim.csv calibracion/guia_real.csv
python3 p3_figuras.py calib-carril --csv calibracion/carril_sim.csv calibracion/carril_real.csv
python3 p3_figuras.py tilt         --csv calibracion/barrido_tilt_sim.csv calibracion/barrido_tilt_real.csv
```
Todas salen en `figuras/` como PDF y PNG, con título, ejes con unidades y leyenda. Recuerda que la memoria tiene que **interpretarlas**.

## Decisiones de diseño (para la memoria)

- **Carril con OpenCV**, no con una CNN. Cada parámetro tiene significado físico y se reajusta en el aula sin reentrenar.
  - El centro del carril se expresa en *anchos de carril* fila a fila, lo que compensa la perspectiva.
  - La validez combina la cobertura de filas y el residuo del ajuste.
  - El carril se busca a resolución completa en la ROI, porque reducir antes la imagen borra las líneas lejanas.
- **Guía**:
  - El tamaño aparente se convierte en metros con `d = k·t^(-p)`, calibrado en cada mundo, para que la observación signifique lo mismo en los dos.
  - La caducidad por timestamp evita tomar por visible una detección vieja, que el puente reenvía cada 0,2 s.
  - La derivada de la distancia permite anticipar las frenadas y las paradas de C4.
- **Datos no válidos**: el carril y el guía conservan su último valor, pero la red ve `carril_valido`, `carril_t_sin`, `guia_visible` y `guia_t_sin`. La **parada operativa** (v = w = 0) actúa por encima de la política en estos casos, y se registra:
  - el carril lleva más de `tiempo_max_sin_carril_s` sin verse y además no se ve al guía;
  - no llegan imágenes;
  - el IR se activa, si se configura.
- **Recompensa**: producto de grados de cumplimiento (separación × orientación × carril) más moldeado por potencial y castigo por fallo. No hay pesos a mano, igual que en la P1.
- **Reality gap**:
  - calibración de motores (`factor_v`/`factor_w`), del detector del guía (k, p) y del carril (umbrales, ancho);
  - aleatorización de dominio en el entrenamiento (escala de la distancia, ruido en x y en el carril, pérdidas de detección, escala de las ruedas), en `simulador.aleatorizacion`.
- **Pan/tilt**: el tilt se elige con `--barrido-tilt`. Para estudiar el pan, se entrena un segundo modelo con `politica.accion.pan.activo = true` (añade la acción y la observación del pan) y otra etiqueta, por ejemplo `python3 p3_entrenar.py --entrenar --etiqueta C4pan --semilla 0`, y se comparan las métricas.
- **Calentamiento de SAC**: los primeros 1000 pasos sólo llenan el búfer con acciones que avanzan hacia el guía y el carril, con ruido. Es exploración, no un controlador: después actúa la política.

## Valores provisionales que hay que medir

| Parámetro | Herramienta |
|---|---|
| `simulador.guia`, `guia.etiquetas`, `guia.resolucion_deteccion_px`, `camara.resolucion_px`, `camara.frecuencia_esperada_hz` | `--diagnostico` |
| `politica.accion.factor_v`, `factor_w`, `simulador.rumbo` | `--calibrar-movimiento` |
| `camara.tilt_deg` | `--barrido-tilt` |
| `carril.umbrales_hsv`, `carril.roi` | `--capturar` + `p3_carril.py` |
| `carril.ancho_carril_frac`, `simulador.carril_real` | `--calibrar-carril` |
| `guia.distancia_k`, `distancia_p`, `fov_horizontal_deg` | `--calibrar-guia` |
| `simulador.protocolo.contacto_m` | `--comprobar` con el seguidor tocando al guía |
| `ir.saturacion` (real) | lectura del IR con el guía a ~5 cm |
