# Estado del plan de mejoras

El plan original está completado para el uso previsto: una persona ejecuta el visualizador localmente,
observa activaciones, compara pasadas y puede ablacionar una neurona. Sobre esa base se añadió una
**fase MoE** (ruteo de expertos y ablación de experto) sin cambiar el modo denso. La escala visual por
capa se conserva como opción, con la escala global como valor predeterminado.

Se añadió además el **comparador cross-model** (pestañas `A / B / Comparar` y métricas normalizadas
de cómputo y ruteo), que funciona en CPU con `mixtral-tiny`. La fase **GPU** (OLMoE/Mixtral reales y un
denso de 8B) queda como siguiente objetivo y no está implementada en esta entrega.

## Estado

| Área | Estado | Resultado |
|---|---|---|
| Fiabilidad del WebSocket | Hecho | Validación de mensajes, errores legibles, recuperación de la UI y decodificación incremental. |
| Modelo y generaciones | Hecho | Carga protegida por lock; las generaciones se serializan para compartir un solo modelo sin mezclar estado. |
| Rendimiento | Hecho | KV cache, reutilización del prefill, caché limitado a la última posición y payload reducido a la capa visible. |
| Interfaz y atención | Hecho | Cambio de capa, atención top-8 explicada, canvas limitado a ~30 fps, soporte retina y un punto de partida con dos recorridos (explorar o comparar). |
| Muestreo e informe | Hecho | Controles de muestreo completos e informe con semántica documentada. |
| Comparación, ablación y exportación | Hecho | Comparación A/B, ablación de neurona/experto o grupo en la misma capa, semilla reproducible, diff baseline vs ablación con captura completa, resumen de cambios por delta, CSV, Parquet y manifiesto. |
| Empaquetado y documentación | Hecho | Docker CPU, dependencias fijadas y requisitos de memoria documentados. |
| Calidad continua | Hecho | Tests unitarios y de integración, lint y CI. |
| Uso educativo | Hecho | Presets de actividad, guía de clase con pasos/preguntas/advertencias, progreso guardado, modo presentación, reinicio por alumno y preguntas/advertencias en contexto en los paneles clave. |
| Reproducibilidad y CLI | Hecho | Manifiesto JSON por corrida (versiones, device/dtype, semilla, parámetros), botón de descarga, metadatos en Parquet y `scripts/run_capture.py`. |
| Informe imprimible | Hecho | Botón Imprimir con vista limpia para guardar el informe como PDF. |
| Atención explicada | Hecho | Introducción en lenguaje llano, frase «Lectura» dinámica, etiquetas sin jerga y ayudas **?**. |
| Forma del mapa | Hecho | Selector cuadrícula / cerebro / chip; decorativo, la cuadrícula sigue por defecto. |
| Ayuda contextual | Hecho | Iconos **?** con popover explicativo en cada control de muestreo y entrada. |
| Escala visual por capa | Hecho | Opción para ajustar el contraste a la capa visible; la escala global sigue disponible. |
| MoE (fase 1/2) | Hecho | Detección de arquitectura, unidad «experto», ruteo por capa, carga acumulada, parámetros activos y ablación de experto con `mixtral-tiny`. |
| Comparador cross-model | Hecho | Pestañas `A / B / Comparar`; diff por unidad con el mismo modelo y métricas normalizadas (cómputo activo, cobertura y entropía del ruteo) entre modelos o arquitecturas distintas. |
| Paquete offline | Hecho | `Dockerfile` con target `offline`, `scripts/preload_models.py` y `docker-compose.offline.yml` para imagen con Qwen y `mixtral-tiny` precargados. |
| Logit lens | Hecho | Predicción top-k por capa para el último token, calculada en backend y mostrada en panel dedicado con payload acotado. |
| GPU (fase 3) | Hecho (base) | `VISUALIZER_DEVICE`/`VISUALIZER_DTYPE`, guardia de VRAM, presets para OLMoE / Mixtral-8x7B / Llama-3.1-8B. La prueba real con esos modelos depende de hardware/GPU disponible. |

Los detalles de implementación y uso están en [NEXT_STEPS.md](./NEXT_STEPS.md) y [README.md](./README.md).

## Alcance deliberado

Estas capacidades no son requisitos para el uso local previsto y no forman parte de tareas pendientes:

- **Concurrencia real:** las generaciones se ejecutan en serie; un segundo cliente espera en cola. No se
  crearán instancias paralelas del modelo.
- **Más tipos de intervención:** la ablación admite una neurona/experto o un grupo en la misma capa. No se planifica activation patching.
- **Más datos de atención o contexto:** se mantiene el top-8 por cabeza y el límite de 512 tokens de entrada.
- **Otras plataformas o infraestructura:** no se planifica migración a nnsight/NDIF. La variante GPU
  (diseño de dispositivo/dtype, guardia de VRAM y presets) queda para la fase siguiente, no para esta
  entrega.
- **Compresión de Parquet:** se mantiene el escritor actual sin compresión ni dependencias adicionales.
- **Más pruebas de interfaz:** las pruebas UI adicionales para comparación, exportación, reconexión y
  cambio de capa no son necesarias para el alcance actual.

## Decisiones de visualización

- La **escala global** es el valor predeterminado y permite comparar magnitudes entre capas.
- **Escala por capa** es una opción visual para distinguir mejor activaciones pequeñas cuando otra capa
  tiene un valor atípico. Al activarla, los colores de capas distintas dejan de ser comparables; los
  valores numéricos, rankings, informes y exportaciones no cambian.
- En el mapa diferencial se conserva la escala propia de `máx |Δ|`.

## Verificación y cierre

- La suite configurada cubre sampling, validación, decodificación, generación, estado de sesión,
  endpoint WebSocket y salud; las pruebas de integración con modelo real y de navegador tienen sus
  marcadores correspondientes.
- La prueba de navegador para la escala por capa está añadida en
  `tests/test_frontend_ablation.py`. En el entorno donde se incorporó, Playwright no estaba disponible,
  así que esa prueba se omitió; el comportamiento sí se comprobó manualmente en navegador.
- El **comparador cross-model** está implementado en el cliente: con el mismo modelo ofrece el diff por
  unidad y, si cambia el modelo o la arquitectura, pasa a métricas normalizadas. Se sumaron presets de
  clase, guía guiada, manifiesto de corrida y CLI para capturas reproducibles. La **fase GPU** agrega
  configuración de `VISUALIZER_DEVICE`/`VISUALIZER_DTYPE`, guardia de VRAM y presets para OLMoE,
  Mixtral-8x7B y Llama-3.1-8B; la prueba real con esos modelos depende de hardware disponible. No se
  promete comparar índices de neurona con índices de experto: son unidades distintas.
