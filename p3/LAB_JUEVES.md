# Laboratorio del jueves 10 (16:00–17:00): calibrar y evaluación DESPUÉS

## Qué hay que traerse del laboratorio

1. **Evaluación DESPUÉS:** 3 recorridos en C4 con las semillas 1, 2 y 3, usando `perfil_real.json` ya adaptado.
2. **Vídeo** del seguidor siguiendo al guía, con cambios de velocidad y alguna parada. Se puede grabar durante la DESPUÉS.
3. **Calibraciones:** motores, carril y comprobación de la caja del guía.

Si falta tiempo, la prioridad es **1 + 2**. No repitáis la ANTES: ya está en `p3_eval/`.

## Qué ha cambiado desde ayer (ya hecho, no hay que tocarlo)

- **Caja fantasma:** el detector del robot real manda a menudo una caja falsa, con el centro en el borde inferior (x 240, y 640, 97×97). Era la culpable de que la distancia estimada se quedara en 0,39 m y de que la calibración del guía saliera mal. Ahora se descarta (`guia.descartar_borde_inferior`).
- **Distancia al guía:** recalculada sin las cajas falsas: `k = 0,152`, `p = 1,0`, con un error de 3 mm.
- **Carril:** el umbral del blanco es ahora `S < 30`. La pared de madera clara ya no se marca como línea.
- **Diagnóstico:** ahora guarda `calibracion/diagnostico_real_caja.png`, con la caja del guía dibujada en verde.

---

## Antes de entrar

- Portátil cargado. Comprobad que hay una copia de `p3_runs/sac_C4_s0/` aparte.
- **Móvil del seguidor:** quitad el bloqueo automático de pantalla (Ajustes → Pantalla → Suspender: el máximo). Ayer la imagen se cortó dos veces por esto.
- La **misma iluminación** que ayer. Apuntad cómo está.
- Un móvil para grabar el vídeo.

## 16:00. Arrancar (5 min)

Las IP de ayer eran: seguidor `10.20.27.190` y guía `10.20.30.35`. **Comprobadlas en la app**, porque pueden cambiar.

**T1** (contenedor):
```bash
ros2 run robobo_ros2 robobo_container --ros-args -p ip:=10.20.27.190 -p modules:="['camera','object_recognition']"
```

**T2** (contenedor):
```bash
cd /docker-ros/ws/ria-practicas/p3/codigo_fuente
ros2 topic hz /robobo/robot_0/smartphone/camera/image_raw
```
Tiene que salir `average rate`. Sal con Ctrl-C.

**T3** (PowerShell de Windows), con el guía en su salida:
```powershell
cd C:\Users\frann\Documents\Universidad\Q9\RIA\pc-robobo_new\Windows\docker-ros\ws\ria-practicas\p3\robot_guia\robot_guia
python guia_robobo.py --ip 10.20.30.35 --comprobar
```

## 16:05. Comprobar la caja del guía (3 min)

Con los dos robots **quietos**, pon el guía a unos 0,5 m del seguidor y **claramente a su derecha**. En T2:
```bash
python3 p3_herramientas.py --diagnostico --perfil perfil_real.json
```

Abre `codigo_fuente/calibracion/diagnostico_real_caja.png`:
- **La caja verde cae encima del guía:** todo bien. Sigue.
- **La caja cae en el lado contrario:** en `perfil_real.json`, dentro de `"guia"`, añade `"espejo_caja": false,` y repite. Ahora la caja tiene que caer encima.
- **No se crea la imagen de la caja:** el detector no ve al guía. Acércalo y repite.

En la imagen, el rótulo "ROB-7CG" del guía tiene que leerse **al derecho**. Si sale al revés, pon `camara.espejo` en `false`.

## 16:10. Motores (5 min)

```bash
python3 p3_herramientas.py --calibrar-movimiento --perfil perfil_real.json --segundos 5 --guardar
```
- **Recta:** marca con cinta dónde empieza y escribe en metros lo que ha recorrido.
- **Giro:** escribe los grados que ha girado, sumando las vueltas completas.

## 16:15. Carril (7 min)

```bash
python3 p3_herramientas.py --calibrar-carril --perfil perfil_real.json --posiciones 4 --guardar
```
1. **Cuatro veces:** coloca el robot **centrado** en el carril exterior, recto, en una recta, y pulsa Enter.
2. Después pide **desplazamientos**. Escribe cuánto lo has movido y pulsa Enter. Por ejemplo:
   - desplázalo 0,05 m hacia el interior y escribe `0.05`;
   - hacia el exterior, `-0.05`;
   - también `0.03` y `-0.03`.
3. Una línea vacía termina la calibración.

## Opcional, si sobra tiempo: alcance del detector (5 min)

Ayer, a 0,50 m, el detector no vio al guía ninguna vez. Para saber hasta dónde lo ve, con el guía quieto y centrado:
```bash
python3 p3_herramientas.py --calibrar-guia --perfil perfil_real.json --distancias 0.25,0.35,0.45,0.55 --guardar
```
- Apunta cuántas detecciones salen a cada distancia.
- Si el ajuste sale raro (p lejos de 1 o error RMS > 0,05 m), vuelve a poner `distancia_k: 0.152` y `distancia_p: 1.0` en `perfil_real.json`.

## 16:22. Evaluación DESPUÉS, con vídeo (25 min)

**Antes de empezar**, en T3: `python guia_robobo.py --ip 10.20.30.35 --comprobar`, y `--recentrar` si avisa. Ayer el guía se salía de su carril en las curvas.

**Si en un recorrido el guía se sale de su carril o se para (`SIN CARRIL`):**
1. Termina el recorrido con `i` + Enter.
2. Apunta que fue culpa del guía.
3. Repítelo con la misma semilla.

```bash
python3 p3_entrenar.py --evaluar --perfil perfil_real.json --modelo p3_runs/sac_C4_s0 --configuracion C4 --episodios 3 --etiqueta despues
```

**Cada recorrido:**
1. Guía en su salida y seguidor detrás, a unos 0,35 m.
2. **Empezad a grabar.**
3. Pulsa **Enter en T2**.
4. Enseguida, en **T3**:
   ```powershell
   python guia_robobo.py --ip 10.20.30.35 --perfil C4 --duracion 120 --semilla 1
   ```
   En el segundo recorrido, `--semilla 2`; en el tercero, `--semilla 3`.
5. Anotad los eventos en T2 con la letra y Enter:

   | Tecla | Cuándo |
   |---|---|
   | `c` | contacto con el guía |
   | `s` | sale del carril |
   | `p` | el guía para y el seguidor también |
   | `f` | el guía para y el seguidor no |

6. Para terminar el recorrido:
   - **`v` + Enter** si el guía acaba sus 120 s sin que hayáis intervenido;
   - **`i` + Enter** si hay que coger el robot.

   **Nunca Ctrl-C en T2:** rompe la conexión con ROS. En T3, Ctrl-C sí vale para parar el guía.

## 16:50. Más vídeo si hace falta

T2:
```bash
python3 p3_entrenar.py --ejecutar --perfil perfil_real.json --modelo p3_runs/sac_C4_s0
```
T3:
```powershell
python guia_robobo.py --ip 10.20.30.35 --perfil C4 --duracion 180
```

## Antes de irte

- Pasa el vídeo al portátil, en `p3/videos/`. No hagas commit del vídeo: pesa más de lo que admite GitHub.
- Comprueba que existen `p3_eval/*_real_despues_*.csv`, `calibracion/movimiento_real.csv` y `calibracion/carril_real.csv`.
- Haz commit de `perfil_real.json`, `p3_eval/` y `calibracion/`, y después `git push`.

## Si algo falla

| Síntoma | Qué hacer |
|---|---|
| `No llegan imágenes` | Pantalla del móvil del seguidor encendida y app en primer plano. Ctrl-C en T1 y relanzar el puente. |
| Muchos `wait` y `Error: Establish connection` en T1 | IP equivocada, app cerrada u otro portátil conectado a ese robot. |
| El seguidor se para con `PARADA` | No ve ni carril ni guía. Si pasa siempre, mira `diagnostico_real_carril.png`. |
| `El perfil no es compatible con el modelo` | Se ha tocado `politica.normalizacion` o `politica.accion`. Deshazlo. |
