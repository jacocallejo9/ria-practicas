<!--
BORRADOR con el formato de la declaración de la P1 (plantilla de la asignatura, máximo
una página de contenido). Se pasa a la plantilla .docx (p2/RIA_P2_Declaracion_IA.docx) y
se exporta a Declaracion_IA/RIA_P3_Declaracion_IA.pdf.
Revisad cada fila: tiene que describir lo que hicisteis VOSOTROS. Lo que va entre [[ ]]
lo tenéis que completar o confirmar.
-->

# Declaración de uso de asistentes de IA

| | |
|---|---|
| Práctica | P3 · Seguimiento autónomo de un vehículo guía en la RoboboCity |
| Autores | Jacobo Callejo Iribarren · Francisco Novo Rego |
| Fecha | [[fecha de entrega]] |

## 1. Herramientas utilizadas

| Herramienta | Versión o fecha de acceso | Modalidad |
|---|---|---|
| Claude Code | Modelo Opus 5.5, diciembre de 2026 | Agente con acceso a los archivos del proyecto (extensión de VS Code) |

## 2. Uso por partes de la práctica

| Parte | Qué se pidió | Qué se aceptó, qué se modificó y qué se descartó |
|---|---|---|
| Análisis del enunciado | Resumen de lo que pide la P3 y plan de trabajo. | [[Aceptado / qué cambiasteis]] |
| Percepción del carril y del guía | Detector de carril con OpenCV y percepción del guía con `detected_object`, con validez y caducidad. | [[Aceptado; umbrales y ROI ajustados por nosotros con capturas del simulador y del aula]] |
| Calibraciones | Herramientas de diagnóstico y calibración (motores, guía, carril, tilt), reutilizando el procedimiento de la P1. | [[Aceptadas; las medidas las tomamos nosotros en los dos mundos]] |
| Entorno, recompensa y entrenamiento | Entorno Gymnasium común a simulación y real, recompensa como en la P1, SAC con reanudación desde checkpoint. | [[ ]] |
| Perfiles | `perfil_sim.json` y `perfil_real.json` con unidades, y comprobación de compatibilidad con el modelo. | [[ ]] |
| Métricas y figuras | Métricas del apartado 4 y figuras a partir de los registros. | [[ ]] |
| Memoria | Estructura de la memoria y redacción del diseño a partir del código. | [[Revisada y reescrita por nosotros; resultados e interpretación nuestros]] |

## 3. Errores del asistente detectados

| Qué estaba mal | Cómo se detectó | Qué se hizo |
|---|---|---|
| El perfil suponía que el guía era el robot 1 del simulador. | `--diagnostico` sólo listaba el robot 0; el guía era el objeto `PATHFOLLOWROBOBO`. | Se corrigió `simulador.guia` en el perfil. |
| [[Errores que encontréis en el entrenamiento, el laboratorio o las figuras]] | [[ ]] | [[ ]] |

[[Opcional, sólo si queréis contarlos. Estos fallos los encontró el propio asistente al probar el código en un mundo simulado sin ROS, antes de entregárnoslo; no los detectamos nosotros:
- la duración de una parada del guía se medía mal en las métricas;
- las líneas finas del carril desaparecían al reducir la imagen antes de umbralizar;
- al reanudar un entrenamiento, la numeración de episodios volvía a empezar.]]

## 4. Qué se hizo sin asistente, y por qué

[[Por ejemplo: todas las ejecuciones en el simulador y en el aula (calibraciones, entrenamiento, evaluaciones ANTES y DESPUÉS, vídeo), la configuración del guía, el ajuste de los umbrales del carril real, la elección del modelo final y la interpretación de los resultados.]]

## 5. Declaración de responsabilidad

Hemos revisado todo el contenido entregado y asumimos la responsabilidad sobre él. Los resultados de la evaluación proceden de ejecuciones reales hechas por nosotros. Entendemos y podemos explicar el código que entregamos.

| Firma | Firma |
|---|---|
| Jacobo Callejo Iribarren | Francisco Novo Rego |
