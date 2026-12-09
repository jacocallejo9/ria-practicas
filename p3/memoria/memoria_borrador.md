<!--
BORRADOR. Estructura del apartado 6.1 del enunciado. El diseño está redactado a partir
del código y de los perfiles; lo que va entre [[ ]] se rellena con vuestras medidas y
resultados. Al pasarlo a Word: Calibri 11, interlineado sencillo, texto justificado,
máximo 6 páginas más anexos. Figuras y tablas numeradas, con pie y unidades.
Cada figura se INTERPRETA en el texto: qué muestra, por qué importa y qué se concluye.
-->

# Práctica 3. Seguimiento autónomo de un vehículo guía en la RoboboCity

Robótica Inteligente Aplicada. Grado en Inteligencia Artificial.
Jacobo Callejo Iribarren · Francisco Novo Rego

## 1. Diseño

**Flujo.** Cada periodo de control (0,25 s), el seguidor hace lo siguiente:
1. Espera una imagen nueva de `camera/image_raw` (antigüedad máxima de 0,6 s).
2. Lee la última detección de `detected_object`.
3. Calcula la observación normalizada.
4. Publica la acción en `cmd_vel`.

El puente repite la orden cada 0,1 s para que no salte su vigilancia de 0,5 s. El código es el mismo en simulación y en el robot real: el entorno se elige con el perfil (`perfil_sim.json` o `perfil_real.json`).

**Observación** (13 componentes, todas acotadas):

| Grupo | Componentes |
|---|---|
| Guía | visible, x horizontal en [−1, 1], distancia estimada / 1 m, su derivada / 0,3 m/s, tiempo sin verlo / 3 s |
| Carril | validez en [0, 1], desplazamiento lateral en semianchos, ángulo hacia un punto adelantado, curvatura, tiempo sin carril válido / 2 s |
| Otros | proximidad IR frontal y acción anterior (v, w) |

[[Tabla 1: las 13 componentes con rango y origen; se puede copiar de `p3_observacion.py`.]]

**Acción continua.** El vector es (v, w) ∈ [−1, 1]², que se escala a:
- v ∈ [0; 0,30] m/s, sin marcha atrás;
- w ∈ [−0,8; 0,8] rad/s.

Después se divide entre `factor_v` y `factor_w`, la calibración de motores de cada mundo. Así la política pide velocidades reales y la misma red vale en los dos mundos.

**Política.** SAC (Stable-Baselines3) con una MLP de 2×256 para el actor y los críticos.

**Pan/tilt.** El tilt es fijo y se elige con un barrido (Figura [[x]]). [[Pan: o bien la comparación con el modelo C4pan, o bien la justificación de por qué no se incluye: añade una acción y cambia el significado de guia_x.]]

## 2. Percepción

**Carril (OpenCV).** Se eligió OpenCV y no una CNN porque cada parámetro tiene significado físico y se reajusta en el aula sin reentrenar ni etiquetar datos. El proceso es:
1. ROI de la parte inferior de la imagen (58–98 % de la altura).
2. Umbrales HSV de blanco y amarillo, a resolución completa. Reducir la imagen antes borraba las líneas lejanas.
3. Se excluye la caja del guía.
4. Búsqueda de las líneas en 14 filas.
5. En cada fila, el centro del carril se mide en anchos de carril, lo que compensa la perspectiva.
6. Ajuste polinómico ponderado, del que salen desplazamiento, ángulo y curvatura.

La **validez** combina la cobertura de filas con el residuo del ajuste. [[Figura: una imagen de simulación y otra real con la máscara y el centro estimado.]]

**Guía.** A partir de `detected_object`:
- Se filtra por etiqueta y por confianza mínima (0,5).
- **Caducidad:** el puente reenvía la última caja cada 0,2 s, así que una detección cuenta como nueva sólo si cambia su timestamp. Si deja de cambiar durante 0,7 s, el guía deja de estar visible.
- **Distancia:** el tamaño aparente se convierte en metros con d = k·t^(−p), calibrado en cada mundo, para que la observación signifique lo mismo en los dos.

**Calibraciones** (las dos primeras en los dos mundos, a distancias y posiciones conocidas):

| Calibración | Simulación | Real |
|---|---|---|
| Guía (k, p y campo de visión) | k = [[ ]], p = [[ ]], RMS [[ ]] m, campo de visión [[ ]]° | k = [[ ]], p = [[ ]], RMS [[ ]] m |
| Carril (ancho en la imagen, desplazamiento percibido frente al real) | [[ ]] | [[ ]] |
| Motores | factor_v = [[ ]], factor_w = [[ ]] | factor_v = [[ ]], factor_w = [[ ]] |

[[Figuras `calib-guia` y `calib-carril`, con su interpretación: ¿la relación es la misma en los dos mundos? ¿dónde difiere?]]

## 3. Entrenamiento

**SAC:**

| Parámetro | Valor |
|---|---|
| Tasa de aprendizaje | 3·10⁻⁴ |
| Búfer | 200 000 |
| Lote | 256 |
| τ | 0,005 |
| γ | 0,99 |
| Coeficiente de entropía | automático |
| Pasos de calentamiento | 1 000 |
| Episodios | de hasta 400 pasos (100 s) |
| Total | [[N]] pasos (unas [[h]] h) |

En el calentamiento, el búfer se llena con acciones que avanzan hacia el guía y el carril, con ruido: es exploración, no un controlador.

**Recompensa:** r = C_sep · C_ori · C_carril + moldeado por potencial (Φ_sep + Φ_carril), con −1 al fallar y −0,5 por contacto. Cada grado de cumplimiento vale 1 dentro de su banda y baja linealmente hasta 0 en el límite de fallo:
- separación: 0,25–0,50 m;
- orientación: ±15°;
- carril: el semiancho.

Como el producto exige cumplir las tres a la vez, no hay pesos puestos a mano. La recompensa usa la verdad del terreno del simulador, pero la política no la ve.

**Aleatorización de dominio:**
- por episodio: escala de la distancia estimada (×0,85–1,15) y de las ruedas (v ×0,9–1,1, w ×0,85–1,15);
- por paso: ruido en x del guía y en el carril, y pérdidas de detección (3 % del guía, 5 % del carril).

[[Figura `curvas`: recompensa por episodio frente a la línea base aleatoria. Interpretarla. Modelo final elegido y por qué.]]

## 4. Parametrización

Los dos perfiles tienen la misma estructura: cámara, carril, guía, IR, política (acción y normalización), seguridad y, sólo en simulación, el simulador. Todos los parámetros llevan la unidad en el nombre (`_m`, `_s`, `_ms`, `_rads`, `_deg`, `_hz`, `_px`, `_frac`).

**Contrato con el modelo.** La normalización, los límites de la acción y las escalas del carril tienen que coincidir. Al cargar el modelo, el programa compara ese contrato con el que se guardó en `meta.json` y se niega a ejecutar si no coincide. Lo que cambia entre mundos son los umbrales HSV, la ROI, el ancho del carril, k y p, `factor_v` y `factor_w`.

**Datos no válidos.** El carril y el guía conservan su último valor, y la red sabe que es viejo por la validez, la visibilidad y los tiempos sin dato. La **parada operativa** (v = w = 0) actúa por encima de la política y se registra cuando:
- llevamos más de 2 s sin carril y además no se ve al guía;
- no llegan imágenes durante más de 1 s;
- el IR supera su umbral, si se configura.

## 5. Resultados

[[Tabla: métricas por configuración en simulación (C4 sobre todo, y C1–C3) para el modelo y para la política aleatoria: recorridos sin intervención, % de pasos fuera del carril, contactos y paradas superadas. Sale de `p3_metricas.py`.]]
[[Figuras `series` y `recorrido` de un recorrido de C4, con su interpretación: frenadas y paradas del guía, y dónde se sale del carril.]]

## 6. Reality gap

**Método.**
1. Calibrar motores, detector del guía y carril en el aula.
2. Ajustar los umbrales HSV con capturas reales.
3. Mantener la aleatorización de dominio en el entrenamiento.

**Protocolo.**
1. ANTES: el modelo con el perfil real sin ajustar (sólo etiquetas e IR, que son conexión y no adaptación).
2. Se ajusta.
3. DESPUÉS: el mismo modelo.

Los dos se hacen en C4 con la misma iluminación ([[describirla]]), [[n]] recorridos cada uno.

[[Tabla y figura `comparacion`: ANTES frente a DESPUÉS con las mismas métricas. Interpretarlas.]]

## 7. Conclusiones

[[Capacidades y límites del seguimiento aprendido, generalización a C1–C3 y al real, errores perceptivos (iluminación, perspectiva, detecciones del modelo preentrenado) y mejoras posibles (detector propio, pan activo, afinado con datos reales).]]

## 8. Vídeo

[[Nombre del archivo y qué se ve: variaciones de velocidad y paradas del guía, con sus marcas de tiempo.]]
