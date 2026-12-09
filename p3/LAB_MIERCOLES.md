# Laboratorio del miércoles 9 (13:30–14:30): robot real

## Qué hay que traerse del laboratorio

Si sales con estas cuatro cosas, el miércoles ha ido bien:

1. **Conexión funcionando:** el seguidor manda imagen y ve al guía. Hay que apuntar:
   - la etiqueta con la que lo detecta;
   - la resolución de la cámara;
   - si la imagen llega en espejo;
   - la lectura del IR con el guía pegado.
2. **Evaluación ANTES:** 3 recorridos en C4, con las semillas 1, 2 y 3, usando el perfil real **sin ajustar**. Es la mitad del estudio del *reality gap*.
3. **Capturas del carril real.** Sin ellas no se pueden ajustar los umbrales esta tarde, y el jueves el seguidor no verá el carril.
4. **Calibraciones de motores y de la distancia al guía**, guardadas en `perfil_real.json`.

Si falta tiempo, ese es el orden de prioridad: **1 > 2 > 3 > 4**. La 4 se puede hacer el jueves al principio, la 3 no.

**Que la ANTES salga mal es normal y no es un problema.** El perfil real aún tiene valores provisionales: umbrales del carril, motores y distancia. Esa evaluación existe precisamente para medir lo mal que va **antes** de adaptar. Apunta lo que ves; no intentes arreglarlo en ese momento.

---

## Antes de salir de casa (imprescindible)

- [ ] **Instalar las dependencias del guía en Windows.** Ahora mismo NO están, y sin ellas el guía no arranca:
  ```powershell
  pip install robobopy robobopy-videostream opencv-python numpy
  cd C:\Users\frann\Documents\Universidad\Q9\RIA\pc-robobo_new\Windows\docker-ros\ws\ria-practicas\p3\robot_guia\robot_guia
  python guia_robobo.py --simulado --perfil C4 --duracion 10
  ```
  ✅ Tienen que salir líneas con `m/s · líneas ID · error ...`.
- [ ] **Parar el entrenamiento** con Ctrl-C en T2, si sigue en marcha. Al parar guarda `modelo.zip`.
- [ ] **Elegir el modelo:**
  - si no da tiempo a compararlos en el simulador, usa el checkpoint de 88.000 pasos, que es un tramo bueno comprobado;
  - si hay tiempo, evalúa en sim el de 88.000 y el final (5 episodios de C4 cada uno) y quédate con el mejor.

  En las órdenes de abajo, `MODELO` es uno de estos:
  ```
  p3_runs/sac_C4_s0/checkpoints/modelo_88000_steps.zip     (el de 88.000 pasos)
  p3_runs/sac_C4_s0                                        (modelo.zip, el último)
  ```
- [ ] Copia de seguridad de `p3_runs/sac_C4_s0/` en un USB o en la nube.
- [ ] Portátil cargado, cargador, cinta métrica, cinta de carrocero y un móvil para grabar.

---

## En el laboratorio, paso a paso

Sin RoboboSim. El portátil y los dos robots tienen que estar **en la misma wifi**. Apunta dos IP:
- la del **guía** (el del profesor);
- la de **vuestro seguidor**.

### 13:30. Arrancar (5 min)

**PowerShell** (en `...\pc-robobo_new\Windows`), una ventana para T1 y otra para T2:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\start.ps1
.\terminal.ps1
```

**T1, puente del seguidor:**
```bash
ros2 run robobo_ros2 robobo_container --ros-args -p ip:=<IP_SEGUIDOR> -p modules:="['camera','object_recognition']"
```

**T2:**
```bash
cd /docker-ros/ws/ria-practicas/p3/codigo_fuente
```

**T3** es PowerShell de **Windows**, fuera de Docker:
```powershell
cd C:\Users\frann\Documents\Universidad\Q9\RIA\pc-robobo_new\Windows\docker-ros\ws\ria-practicas\p3\robot_guia\robot_guia
python guia_robobo.py --ip <IP_GUIA> --comprobar
```
Coloca antes el guía centrado al principio de la recta junto a la mesa del profesor, en el carril exterior.
- ✅ Termina con `todo en orden`.
- Si avisa de que la referencia se ha movido: `python guia_robobo.py --ip <IP_GUIA> --recentrar`, con el robot bien centrado.

### 13:35. Diagnóstico del seguidor (5 min)

Pon el guía delante del seguidor, a unos 0,35 m y **un poco a la derecha** desde el punto de vista del seguidor:
```bash
python3 p3_herramientas.py --diagnostico --perfil perfil_real.json --guardar
```

**Qué mirar en la salida:**

| Línea | Qué apuntar o decidir |
|---|---|
| `Imágenes: N en 10.0 s -> X Hz ... Resolución: (ancho, alto)` | N > 0. La resolución y la frecuencia ya quedan guardadas. |
| `etiqueta "<X>": ... x máx ... y máx ...` | La etiqueta del guía, que se pone en `guia.etiquetas`. |
| `*** N detecciones con x/y por encima de ...` | Si aparece, `guia.resolucion_deteccion_px` = la resolución medida (mismo orden ancho, alto). |
| `Última detección: {'x': ...}` | **Espejo:** con el guía a la derecha, x tiene que ser mayor que la mitad del ancho. |
| `IR: [...]` | Ver abajo. |

**Espejo.** Abre `codigo_fuente/calibracion/diagnostico_real.png`:
- si el guía sale a la **izquierda** de la imagen (o un texto de la sala sale al revés), o la x sale menor que la mitad del ancho, pon `"espejo": true` en `camara` de `perfil_real.json`;
- si sale a la derecha, déjalo en `false`.

**IR.** Acerca el guía a unos 5 cm del frontal del seguidor y repite el diagnóstico (sin `--guardar`). Del `IR: [...]` coge el valor más alto de las posiciones 0, 2 y 4 y ponlo en `ir.saturacion`.

### 13:42. Ajustes de conexión y copia del perfil (2 min)

En `perfil_real.json` (VS Code, o `nano` en T2) cambia sólo esto:
- `guia.etiquetas`: `["<X>"]`;
- `guia.resolucion_deteccion_px`, si hacía falta;
- `camara.espejo`;
- `ir.saturacion`.

Son de conexión, no de adaptación: por eso van antes de la copia.

```bash
cp perfil_real.json perfil_real_antes.json
```

### 13:45. Evaluación ANTES: 3 recorridos (15 min)

```bash
python3 p3_entrenar.py --evaluar --perfil perfil_real_antes.json --modelo MODELO --configuracion C4 --episodios 3 --etiqueta antes
```

**Cada recorrido:**
1. El guía en su salida y el seguidor detrás, a unos 0,35 m, en el mismo carril.
2. T2 pide Enter: púlsalo y el seguidor arranca.
3. Enseguida, en T3:
   ```powershell
   python guia_robobo.py --ip <IP_GUIA> --perfil C4 --duracion 120 --semilla 1
   ```
   En el segundo recorrido usa `--semilla 2` y en el tercero `--semilla 3`.
4. Durante el recorrido, en T2 se escribe una tecla y se pulsa Enter:

   | Tecla | Cuándo |
   |---|---|
   | `v` | el guía termina sus 120 s sin intervención (fin del recorrido) |
   | `i` | hay que coger el robot: choque inminente, sale de la mesa... (fin del recorrido) |
   | `c` | contacto con el guía |
   | `s` | sale del carril |
   | `p` / `f` | el guía para: el seguidor también para (`p`) o no (`f`) |
   | `x` | terminar la evaluación |

5. Si el seguidor se va claramente o no arranca, pulsa `i` y pasa al siguiente. **Es un dato válido.**

### 14:00. Capturas del carril real (3 min, prioridad alta)

```bash
python3 p3_herramientas.py --capturar --perfil perfil_real.json --segundos 90 --cada 0.5
```
Durante los 90 s, mueve el seguidor **a mano** por el carril:
- centrado;
- desplazado a la izquierda y a la derecha;
- en las rectas y en las curvas;
- con el guía delante a varias distancias.

Apunta el nombre de la carpeta `capturas/real_...` que imprime.

### 14:05. Motores (8 min)

```bash
python3 p3_herramientas.py --calibrar-movimiento --perfil perfil_real.json --segundos 5 --guardar
```
- **Recta:** deja unos 0,8 m libres y marca con cinta dónde empieza. Cuando pare, mide la distancia recorrida en metros y escríbela.
- **Giro:** marca hacia dónde mira al empezar. Escribe los grados girados, sumando las vueltas completas.

✅ Imprime `factor_v = ...   factor_w = ...` y lo guarda.

### 14:15. Distancia al guía (8 min)

```bash
python3 p3_herramientas.py --calibrar-guia --perfil perfil_real.json --distancias 0.25,0.35,0.5 --guardar
```
Con el guía **quieto y centrado**, colócalo a la distancia que pida, medida **centro a centro**, y pulsa Enter.

✅ Imprime `d = k · tamano^(-p)   error RMS ...`. Si sale `Muy pocas detecciones`, falla la etiqueta o la resolución: vuelve al diagnóstico.

### 14:25. Antes de irte (5 min)

- Apunta la **iluminación** (luces, persianas). El jueves tiene que ser la misma.
- Copia `capturas/real_*` en un USB o en la nube; git no la guarda.
- Comprueba que existen:
  - `perfil_real_antes.json`;
  - `p3_eval/*_real_antes_*.csv`;
  - `calibracion/movimiento_real.csv` y `calibracion/guia_real.csv`.

---

## Con qué te vas a encontrar (diferencias con el simulador)

- **No hay verdad del terreno.** Nada termina solo: ni recompensa, ni `guia_perdido`, ni `fuera_calzada`. Los recorridos los cerráis vosotros con `v` o `i`, y las métricas salen de vuestras anotaciones. Hace falta uno al teclado y otro vigilando a los robots.
- **`PARADA` en T2.** Si el seguidor no ve ni el carril ni al guía, se para por seguridad. En la ANTES pasará a menudo, porque los umbrales del carril aún son los provisionales. No es un error.
- **Velocidad distinta.** En el simulador hacía falta multiplicar las órdenes por 2 (`factor_v = 2,06`). En el real está a 1,0 hasta que calibres, así que en la ANTES el seguidor puede ir lento o rápido.
- **Detector distinto.** El modelo del móvil real puede usar otra etiqueta y dar otra confianza. Con poca luz la caja puede bailar o perderse a ratos.
- **Cámara.** Llega por wifi: la frecuencia puede ser menor y con tirones. Si hay muchos `sin_imagen`, acercaos al router o cerrad otras apps del móvil.
- **El guía real** es el del profesor: sigue su carril con OpenCV, y con `--perfil C4` cambia de velocidad y hace paradas durante 120 s. Con las mismas semillas hace siempre lo mismo, así que la DESPUÉS del jueves se compara de forma justa.
- **Batería.** Por debajo del 20 % los motores pierden fuerza y la calibración no vale. Mira el nivel en la app antes de calibrar.

## Si algo falla

| Síntoma | Qué hacer |
|---|---|
| T3: `ModuleNotFoundError: robobopy` | No se instaló en casa: `pip install robobopy robobopy-videostream opencv-python numpy` (con la wifi del aula). |
| El guía no conecta (T3) | IP de la app del guía, la app abierta y la misma wifi. |
| El guía escribe `SIN CARRIL` | `--comprobar` y luego `--recentrar` en la recta de salida. Si sigue, avisa al profesor. |
| `No llegan imágenes` (T2) | Puente con `camera`, IP del seguidor correcta y la app del Robobo abierta. Reinicia T1. |
| Ninguna detección | Guía demasiado lejos o fuera de imagen, o la etiqueta del perfil mal escrita. |
| `El perfil no es compatible con el modelo` | Se ha tocado algo del contrato (`politica.normalizacion`, `politica.accion`, escalas del carril). Deshazlo. |
| El seguidor se va recto sin hacer caso | Es posible en la ANTES. Pulsa `i`, apúntalo y sigue con el plan. |
