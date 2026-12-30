# Plan y estado del proyecto

> Documento único consolidado: estado del plan de mejoras, detalle de implementación y plan de investigación.
> Última consolidación: 2026-12-12.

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
| Recorrido guiado | Hecho | Onboarding con Driver.js (MIT, incluido en `vendor/`): 12 pasos, 13 con un modelo MoE; se abre en la primera visita y se repite desde el encabezado. |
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

---

## Detalle de implementación

## 1. Dockerizar

**Estado:** implementado en `Dockerfile`, `.dockerignore` y `docker-compose.yml`.

**Por qué:** aislar Python 3.14 + torch + transformers, evitar tocar el sistema y poder mover el proyecto
a otra máquina con un comando. El único punto delicado es el modelo: GPT-2 son ~526 MB y Qwen ~1 GB, así
que se deben cachear en un **volumen** (no dentro de la imagen) para no reconstruirla ni re-descargar.

### `Dockerfile`

```dockerfile
FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

# Solo CPU. Para GPU ver la variante más abajo.
COPY requirements.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 \
 && pip install -r requirements.txt

COPY server.py index.html ./

EXPOSE 8000
VOLUME ["/models"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
```

> Las dependencias se fijan en `requirements.txt`. El orden importa: instalar `torch==2.14.1` desde el
> índice **CPU** reduce la imagen de ~3 GB (con CUDA) a ~1.5 GB. El build verificado instala
> `torch 2.14.1+cpu` con `torch.version.cuda is None`; `PIP_NO_CACHE_DIR=1` evita que la imagen engorde
> con las ruedas descargadas.

**RAM medida en el proceso servidor (macOS, CPU):** GPT-2 ~1,2 GB tras cargar y ~1,4 GB de pico con
512 tokens; Qwen2.5-0.5B ~2,3 GB y ~2,7 GB respectivamente. El límite de 6 GB del compose deja margen
para el modelo y el sistema.

### `.dockerignore`

```
.venv/
venv/
__pycache__/
*.pyc
.git/
models/
.cache/
*.log
.DS_Store
```

### `docker-compose.yml`

```yaml
services:
  visualizador:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - hf-models:/models          # el modelo se descarga aquí la primera vez
    # límite de RAM (el server ya descarga el modelo anterior al cambiar)
    deploy:
      resources:
        limits:
          memory: 6g
    restart: unless-stopped

volumes:
  hf-models:
```

### Comandos

```bash
docker compose up --build        # primera vez: descarga el modelo dentro del volumen
# abrir http://localhost:8000
docker compose down              # los modelos quedan en el volumen hf-models
docker compose down -v           # borra también los modelos (se re-descargarán)
```

Notas:
- Para muchos usuarios concurrentes, los hooks globales (`activations` compartido) se pisan entre conexiones.
  Habría que usar un `LanguageModel`/hooks **por conexión** o serializar las generaciones.
- Solo hace falta exponer el puerto 8000; la UI se sirve desde el mismo proceso (`GET /`).

---

## 2. Migrar a TransformerLens

**Estado:** implementado en `server.py` con **TransformerLens 4.2**. En la v4 se eliminó
`HookedTransformer`; el reemplazo es `TransformerBridge.boot_transformers(...)`.

**Qué es:** librería de interpretabilidad mecanicista. En lugar de calcular a mano las rutas internas
(`model.transformer.h[i].mlp.act`, `model.model.layers[i].mlp.act_fn`), expone un **caché de activaciones
con nombres estándar** por capa y por hook point, y trae utilidades de intervención.

**Qué gana este proyecto:**
- Un nombre estable para "las neuronas de la MLP": `blocks.{i}.mlp.hook_post` (dimensión `d_mlp`).
- En MLPs con compuerta (Qwen/LLaMA) ese hook ya es `act(gate_proj(x)) * up_proj(x)`, es decir, la
  **neurona completa**; antes solo se capturaba `act_fn(gate_proj(x))`.
- Ablación / activation patching en una línea, para comprobar *qué hace* una neurona (no solo verla).
- Multi-modelo consistente: `gpt2`, `pythia-*`, `llama`, `gemma`, `qwen`, etc., con los mismos nombres.

**Instalación:** `pip install "transformer-lens>=4.2"`

**Implementación actual (reemplazo del hook manual):**

```python
from transformer_lens.model_bridge import TransformerBridge

bridge = TransformerBridge.boot_transformers(hf_id, device="cpu", tokenizer=tokenizer)

# Cachear solo las 12/24 activaciones MLP, no los ~637 hook points del modelo.
logits, cache = bridge.run_with_cache(
    input_ids,
    names_filter=lambda name: name.endswith(".mlp.hook_post"),
    return_cache_object=False,
)
acts = cache["blocks.0.mlp.hook_post"]            # [1, n_tokens, d_mlp]
neurons_layer0 = acts[0, -1, :].tolist()          # último token, todas las neuronas
```

Decisiones de la migración:
- **Sin `enable_compatibility_mode()`:** ese modo pliega LayerNorm y centra pesos (otra semántica y
  ~1,5 GB extra de RAM en GPT-2). Los pesos HF crudos dan las mismas activaciones que antes, y el alias
  `blocks.{i}.mlp.hook_post` ya está registrado por el bridge.
- **`names_filter`:** el caché por defecto guarda todos los hook points (637 en GPT-2). Filtrar a
  `.mlp.hook_post` baja el pico de ~2,7 GB a ~1,0 GB en GPT-2.
- `run_with_cache` devuelve `(logits, cache)`, donde `logits` es un `Tensor`, no un objeto de Hugging Face.

Nombres útiles del caché (por capa `i`):

| Hook point | Dimensión | Qué es |
|---|---|---|
| `blocks.{i}.mlp.hook_post` | `d_mlp` | **las neuronas** (post-activación, antes de `down_proj`) |
| `blocks.{i}.hook_mlp_out` | `d_model` | salida de la MLP |
| `blocks.{i}.attn.hook_z` | `n_heads × d_head` | atención por cabeza |
| `blocks.{i}.hook_resid_pre` / `.hook_resid_post` | `d_model` | residual stream |

**Intervenciones (lo que hoy no puedes hacer):**

```python
# apagar la neurona 2910 de la capa 11
def ablate(act, hook):
    act[:, :, 2910] = 0.0
    return act

logits = bridge.run_with_hooks(input_ids, fwd_hooks=[("blocks.11.mlp.hook_post", ablate)])

# activation patching: inyectar activaciones de un prompt A en un prompt B
_, cache_a = bridge.run_with_cache(input_ids_a, names_filter="blocks.5.mlp.hook_post")
logits_b = bridge.run_with_hooks(
    input_ids_b,
    fwd_hooks=[("blocks.5.mlp.hook_post", lambda act, hook: cache_a[hook.name])],
)
```

**A tener en cuenta:** el bridge soporta un conjunto de arquitecturas verificadas (no cualquiera de
Hugging Face); `TransformerBridge.check_model_support(hf_id)` lo consulta sin cargar pesos.

---

## 4. Detalle de mejoras implementadas

- **Rendimiento base:** **implementado** — `pos_slice=-1` limita el caché de activaciones/atención a la
  última query, y el forward de calentamiento se reutiliza para muestrear el primer token (sin una
  segunda pasada idéntica por el prompt).
- **KV cache:** **implementado** — el prefill procesa el prompt completo y cada token siguiente pasa solo
  el token nuevo con `past_key_values`; las etiquetas de atención conservan el contexto completo. Si el
  modelo no devuelve caché, se vuelve al forward completo. `VISUALIZER_KV_CACHE=0` permite comparar o
  revertir sin tocar código. Con GPT-2 y 512 tokens de contexto el coste por token bajó de ~0,158 s a
  ~0,012 s (~13×).
- **Docker y RAM:** **implementado** — el `Dockerfile` fija `torch==2.14.1` desde el índice CPU
  (build verificado con `torch 2.14.1+cpu`, sin CUDA) y el README documenta el RSS medido para GPT-2 y
  Qwen. El compose mantiene el límite de 6 GB.
- **Payload por capa (protocolo 2):** **implementado** — el cliente pide `select_layer`; el servidor
  guarda la capa por conexión, responde con `layer` usando el último estado completo y envía en cada
  `step` solo `activations["layer_N"]` más `stats` globales para el informe. El overview (`top`) y la
  atención siguen completos. Medido con GPT-2: ~32–36 KiB por step (antes ~258 KiB); Qwen ~67 KiB
  (antes ~0,8 MB). El cambio de capa es inmediato y no vacía el heatmap.
- **Muestreo y semántica del informe:** **implementado** — la UI expone `top_p` (0–1) y
  `no_repeat_ngram` (0–10) además de los controles existentes; ambos viajan en `params` y se muestran
  en el informe. El informe define “activación más intensa” como máximo valor absoluto (muestra el
  signo), etiqueta la media como `|activación|`, aclara que el récord de atención sale del top-8
  enviado y ya no describe cada token como una “pasada completa” (el prompt se procesa una vez y los
  tokens siguientes reutilizan el KV cache cuando está disponible).
- **Presets, guía de clase, manifiesto y CLI:** **implementado** — presets de actividades 1–5 con
  guía guiada (pasos, pregunta y «no concluir»), progreso guardado, modo presentación y reinicio por
  alumno; preguntas/advertencias en contexto en paneles clave; manifiesto JSON por corrida en `meta`,
  botón de descarga y metadatos en Parquet; informe imprimible/PDF; `scripts/run_capture.py` ejecuta
  capturas sin UI. La ablación con «todas las capas» permite abrir el diff de activaciones baseline vs
  ablación.
- **Ablación #7/#8:** **implementado** — el panel de ablación muestra resumen dedicado de cambios
  (mayores `|Δ|` por unidad y conteo sobre umbral) cuando hay baseline y corrida ablacionada con captura
  completa. La ablación acepta grupo en la misma capa (`neurons`), con compatibilidad hacia atrás con
  `neuron`; la UI permite seleccionar varias unidades con Cmd/Ctrl+clic.
- **Paquete offline #9:** **implementado** — `Dockerfile` target `offline`, `scripts/preload_models.py`
  y `docker-compose.offline.yml` precargan `qwen2.5-0.5b-instruct` y `mixtral-tiny` para uso sin
  descargas en vivo (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).
- **Logit lens #10:** **implementado** — `forward_once` calcula top-k predicciones por capa con
  `ln_final + unembed` sobre el residuo post-bloque del último token; el WS incluye `logit_lens` por
  paso y la UI lo muestra en un panel dedicado con payload acotado.
- **Concurrencia y locks:** **implementado** — `load_lock` evita cargas duplicadas del mismo modelo y
  `generation_lock` serializa las generaciones. El segundo cliente recibe `queued` y espera; las
  activaciones, la atención y la decodificación son locales a cada generación, así que no se mezclan.
- **Decodificación incremental:** **implementado** — cada `step` envía `delta` (con `token` como alias),
  decodificado desde el prefijo completo para no partir caracteres UTF-8 multibyte; los tokens parciales
  de atención quedan vacíos, los especiales se etiquetan con su nombre y `done.generated_text` permite
  reconciliar el stream. El smoke test verifica que no haya `�` ni diferencias entre el stream y el texto
  final.
- **Errores y validación del WebSocket:** **implementado** — Pydantic valida `generate` antes de tocar el
  modelo; los errores de entrada (`invalid_request`, `invalid_json`) no cierran el socket y los fallos
  internos se reportan con `recoverable: false` antes de cerrar con código 1011.
- **MLP con compuerta (Qwen/LLaMA/Gemma):** resuelto con `blocks.{i}.mlp.hook_post`, que es
  `act_fn(gate_proj(x)) * up_proj(x)` (la neurona completa, antes de `down_proj`).
- **Atención:** **implementado** — se captura `blocks.{i}.attn.hook_pattern`, se toma la última query
  y se envían las top-8 conexiones por cabeza; la UI dibuja el fan y el mapa cabezas × tokens.
- **Atención explicada:** **implementado** — introducción en lenguaje llano, frase «Lectura» generada
  con los datos reales de la cabeza seleccionada, etiquetas sin jerga («última palabra», «palabras en
  las que se fija») e iconos de ayuda en los dos gráficos.
- **Atención honesta:** **implementado** — la leyenda y el tooltip aclaran que solo se dibuja el top-8
  por cabeza; las celdas restantes llevan un punto tenue para no confundirlas con atención cero. Los
  tokens especiales de los modelos chat se etiquetan con su nombre real en vez de quedar en blanco.
- **Punto de partida:** **implementado** — la sección superior «¿Qué querés hacer?» ofrece dos
  recorridos: **Ver un modelo trabajando** (exploración) y **Comparar dos pasadas**. Cada tarjeta
  arranca colapsada, con un resumen y **Ver más** para desplegar los pasos. El segundo recorrido activa
  «todas las capas» por el usuario y muestra el estado; no genera nada automáticamente. Está pensado
  para que un docente pueda empezar sin conocer la herramienta.
- **Forma del mapa:** **implementado** — el selector **Forma** dibuja las neuronas como cuadrícula
  (por defecto), cerebro o chip. Es un adorno: cada neurona se asigna a una celda de la máscara y
  hover, clic, brillo y anillo de selección usan esa posición. No cambia valores, rankings ni exportaciones.
- **Ayuda contextual:** **implementado** — cada control de la barra superior tiene un icono **?** que abre
  un popover accesible (teclado, `aria-expanded`, cierre con Esc o clic fuera) con qué es, para qué sirve
  y un consejo. Los textos están en el objeto `HELP` de `index.html`.
- **Escala del heatmap:** **implementado** — la casilla **escala por capa** ajusta los colores al máximo
  absoluto de la capa visible para distinguir activaciones pequeñas frente a valores atípicos. La
  escala global sigue siendo el valor por defecto y permite comparar magnitudes entre capas; el cambio
  es solo visual y no altera valores, rankings, informes ni exportaciones. En el modo diff se mantiene
  la escala propia de `máx |Δ|`.
- **Canvas y retina:** **implementado** — el heatmap y la animación se limitan a ~30 fps, la atención
  solo se redibuja cuando cambia y los canvas escalan su backing store por `devicePixelRatio` (máximo
  2×) manteniendo el tamaño CSS.
- **Soporte MoE:** **implementado (fase 1/2)** — detección de arquitectura por hooks, unidad «experto»
  por capa (`layers_meta`), captura de ruteo (`hook_expert_weights`/`hook_expert_indices`, sin
  `pos_slice=-1`), panel de ruteo con carga acumulada y parámetros activos, ablación que pone a cero el
  peso del experto y deja que TransformerLens re-derive el top-k. Modelo incluido: `mixtral-tiny`
  (`yujiepan/mixtral-8xtiny-random`, pesos aleatorios). El **comparador cross-model** está implementado
  en el cliente con pestañas `A / B / Comparar`: mismo modelo → diff por neurona/experto; modelo o
  arquitectura distintos → métricas normalizadas (parámetros activos, cobertura y entropía del ruteo).
  **Fase GPU (base implementada):** `VISUALIZER_DEVICE`/`VISUALIZER_DTYPE`/`VISUALIZER_MIN_VRAM_GB`,
  guardia de VRAM y presets de registro para OLMoE-1B-7B, Mixtral-8x7B y Llama-3.1-8B. La prueba real
  con esos modelos requiere hardware/GPU y acceso a los pesos.
- **Tests, lint y CI:** **implementado** — `pyproject.toml` concentra la configuración de Ruff y pytest;
  `ruff check`/`ruff format --check` pasan, la suite unitaria excluye los tests `slow` y `ui`, y
  `tests/test_integration_slow.py` valida un forward real de GPT-2 con KV cache. El workflow de GitHub
  Actions usa Python 3.12, caché de Hugging Face, Ruff y `pytest -q -m "not slow and not ui"`; además
  instala Chromium y ejecuta `pytest -q -m ui`, que prueba la ablación con semilla sobre `index.html`
  usando un WebSocket simulado, sin modelos ni FastAPI.
- **Logging y salud:** **implementado** — se sustituyó `print` por `logging` con tiempos de carga,
  forward (contexto, entrada y modo de caché), tamaño de cada payload y errores con traza. `/health`
  informa `model_key` y `ready` sin cargar ni descargar el modelo. `VISUALIZER_LOG_LEVEL` permite ajustar
  el nivel.
- **Informe automático:** **implementado** — resume la generación en lenguaje claro (capa y neurona
  con mayor |activación|, capa con mayor media |activación|, atención más fuerte del top-8, todos los
  parámetros de muestreo y motivo de parada) y explica los términos. Incluye botón para copiar el
  informe.
- **Detalles de robustez:** **implementado** — `index.html` se sirve con una ruta resuelta desde
  `server.py` (no depende del directorio de trabajo), EOS se compara contra un `set` para admitir
  `eos_token_id` escalar o lista, y las etiquetas del overview/detalle usan el `top_k` del servidor. El
  panel ordena por activación con signo y lo explicita para no confundirlo con la magnitud.
- **Comparar prompts:** **implementado** — con **todas las capas** activado, **Guardar A** conserva la
  primera pasada y **Comparar** enfrenta la generación actual con A en la capa visible. El selector
  **Vista** permite comparar la **media de toda la generación**, un **paso concreto por posición** o
  un **token coincidente por contenido**. La alineación por contenido usa la subsecuencia común más
  larga sobre texto normalizado, puede emparejar tokens en posiciones distintas y respeta el orden de
  generación; los repetidos se emparejan en orden. No es una alineación semántica ni por subpalabras.
  El panel muestra las 12 neuronas con mayor `|Δ|`, el signo de `B − A` y los tokens generados en cada
  pasada. **Ver diff en heatmap** reemplaza el mapa, ranking, tooltip, detalle y sparkline por el
  diferencial, con escala propia de `máx |Δ|`; **Ver heatmap actual** lo restaura. Cambiar de capa
  recalcula todo. En el comparador, las pestañas **A** y **B** resumen cada pasada; **Comparar** exige
  el mismo modelo para el diff por unidad y, si cambia el modelo o la arquitectura, usa métricas
  normalizadas.
- **Ablación interactiva:** **implementado** — tras una pasada normal, el botón **Ablar y regenerar**
  repite el mismo modelo, prompt y parámetros con una neurona MLP forzada a `0`. El cliente envía
  `ablation: {layer, neuron}`; el servidor valida el rango y añade un hook temporal a
  `blocks.{layer}.mlp.hook_post` que clona la activación y apaga solo esa neurona. El hook se retira en
  `finally` tras cada forward, también con KV cache, y la captura muestra el `0` real. El panel compara
  el texto base con el ablacionado. Cada generación registra una semilla (`meta.seed`) y la ablación
  reutiliza la de la base, así que con muestreo la comparación es reproducible. No es activation
  patching y el texto puede no cambiar; para una lectura simple conviene `greedy`.
- **Exportar activaciones:** **implementado** — la casilla **todas las capas** activa `capture_all`
  en el mensaje `generate`; el servidor envía entonces todas las capas en cada `step` y el cliente las
  guarda como `Float32Array`. Al terminar, **CSV capa** descarga la capa visible, **CSV todas** descarga
  todas las capas en un único archivo con formato `step,token,layer,neuron,activation` (una fila por
  neurona, capa y token, ordenado por capa y paso) y **Parquet** descarga todas las capas en formato
  columnar. El Parquet se escribe en el navegador sin dependencias: un *row group*, columnas
  `required`, `PLAIN` sin compresión y *Data Page v1*, con esquema `step INT32`,
  `token BYTE_ARRAY (UTF8)`, `layer INT32`, `neuron INT32` y `activation FLOAT`. El modo normal
  mantiene el payload de una sola capa. La preparación es en memoria y pide confirmación si el archivo
  estimado supera los 2 millones de filas.
- **Concurrencia:** el servidor mantiene un solo modelo en RAM y serializa las generaciones; el segundo
  cliente espera en cola. Este comportamiento es deliberado para el uso local y evita duplicar el
  consumo de memoria.

---

## Plan de investigación: «Ver dentro de la IA»

Programa de investigación construido sobre el visualizador de activación neuronal. Documenta las dos
primeras capas del plan: el **programa bandera** (Nivel 1) y las **líneas adyacentes** (Nivel 2). Las
líneas descartadas o de largo plazo quedan fuera, en [Qué no incluye este plan](#qué-no-incluye-este-plan).

Última actualización: 23 de octubre de 2026.

## Contenido

- [Tesis y posicionamiento](#tesis-y-posicionamiento)
- [Principios](#principios)
- [Nivel 1 · Programa bandera](#nivel-1--programa-bandera-ver-dentro-de-la-ia)
- [Nivel 2 · Líneas adyacentes](#nivel-2--líneas-adyacentes)
- [Comparativa](#comparativa)
- [Hoja de ruta](#hoja-de-ruta-18-meses)
- [Cambios de software necesarios](#cambios-de-software-necesarios)
- [Estándares metodológicos](#estándares-metodológicos-obligatorios)
- [Riesgos](#riesgos-y-mitigaciones)
- [Ética, datos y licencia](#ética-datos-y-licencia)
- [Venues](#venues-de-salida)
- [Decisiones abiertas](#decisiones-abiertas)
- [Referencias de partida](#referencias-de-partida)
- [Qué no incluye este plan](#qué-no-incluye-este-plan)

## Tesis y posicionamiento

**Pregunta que ordena todo el programa:** ¿qué pasa cuando la gente mira dentro de la IA?

La interpretabilidad se volvió mainstream (fue reconocida como tecnología disruptiva de 2026), la
transparencia empieza a ser obligación regulatoria y la alfabetización en IA se está volviendo
obligatoria en las universidades. Sin embargo, la evidencia sobre cómo las personas **entienden y
malentienden** el funcionamiento interno de un modelo de lenguaje es escasa, genérica y casi toda en
inglés.

Este proyecto tiene una ventaja poco común: **una herramienta real y terminada** que muestra activaciones
capturadas con TransformerLens, no una maqueta. Eso permite estudiar la comprensión humana con estímulos
auténticos, y permite estudiar el mecanismo con sujetos humanos, en el mismo lugar.

**Posicionamiento buscado:** ser el grupo de referencia en *alfabetización en interpretabilidad* en
español, con evidencia experimental sobre qué cura y qué crea la transparencia. No competir en
interpretabilidad de modelos frontera, donde el hardware y los equipos grandes son decisivos.

**Por qué los modelos pequeños no son una limitación aquí:** el objeto de estudio principal es la
persona que mira, no la capacidad del modelo. GPT-2, Pythia-410m y Qwen2.5-0.5B bastan para producir
activaciones reales, y Pythia aporta además 154 checkpoints de entrenamiento: un activo científico que no
requiere hardware adicional.

## Principios

1. **Medir antes de afirmar.** Ninguna línea avanza sin instrumento, control y pre-registro cuando hay
   seres humanos.
2. **Honestidad sobre la captura.** La atención se muestra truncada al top-8 por cabeza y las
   activaciones son de la última posición. Todo paper y toda figura deben declararlo.
3. **Modelos pequeños, preguntas grandes.** La escala se sustituye por número de condiciones (prompts,
   semillas, checkpoints), no por parámetros.
4. **Español como ventaja, no como traducción.** Instrumentos y estímulos pensados en español desde el
   inicio, no adaptados al final.
5. **Resultados nulos publicables.** El programa incluye la posibilidad de que la visualización no
   ayude, o que perjudique. Ese resultado también es un hallazgo.

---

## Nivel 1 · Programa bandera: «Ver dentro de la IA»

Las cinco líneas comparten un mismo arco: **instrumento → intervención → límites**, con dos líneas de
apoyo que producen material empírico y visibilidad.

### 1.1 Inventario de mitos sobre el interior de un LLM (español)

**Pitch.** Construir y validar un instrumento que mida creencias erróneas concretas sobre cómo funciona
un modelo de lenguaje: que «piensa», que «busca en internet», que cada neurona es un concepto, que la
atención es la explicación, que la temperatura es creatividad, que es una caja negra impenetrable. No
existe bien resuelto en español y las escalas de «AI literacy» existentes miden actitudes y
competencias generales, no modelos mentales del mecanismo.

**Preguntas.** ¿Qué mitos son distinguibles entre sí? ¿Se organizan en factores estables? ¿Discriminan
entre legos, estudiantes y expertos?

**Hipótesis.** H1: el constructo es multidimensional (al menos antropomorfismo, mecanismo y
interpretación de explicaciones). H2: la puntuación correlaciona con formación previa y discrimina a los
expertos.

**Diseño.** Revisión de literatura y de material docente para redactar 40–50 ítems candidatos. Validez de
contenido con 5 jueces (CVI). Entrevistas cognitivas con 12 participantes. Piloto con 150–200 personas.
Análisis factorial exploratorio y confirmatorio, fiabilidad (alfa y omega), validez convergente con una
escala de AI literacy, y validez de grupos conocidos (legos / estudiantes no técnicos / estudiantes de
informática / investigadores en interpretabilidad).

**Medidas.** Puntuación por factor, justificaciones abiertas codificadas, tiempo de respuesta.

**Qué necesita.** Nada de software. Formulario, consentimiento y análisis estadístico.

**Coste.** 4–6 meses. **Riesgo.** Bajo. El riesgo real es quedarse en un cuestionario sin teoría; se
mitiga publicando el marco conceptual junto con el instrumento.

**Salida.** Instrumento validado (versión española, y opcionalmente inglesa), artículo metodológico,
dataset anonimizado.

**Venue.** *Computers & Education*, *International Journal of Human-Computer Studies*, *AIED*,
*Journal of Educational Measurement*.

**Dependencias.** Ninguna. Es la primera pieza y habilita 1.2, 1.3 y 2.10.

---

### 1.2 Intervención en aulas: ¿la visualización cambia el modelo mental?

**Pitch.** Usar la herramienta como tratamiento en carreras **no técnicas** (medicina, derecho,
periodismo, educación, ingeniería) y medir si corrige mitos y mejora la capacidad de anticipar fallos,
frente a un control con el mismo contenido y diagramas estáticos. Es el paper que convierte el
visualizador en evidencia educativa y abre la puerta institucional a otras facultades.

**Preguntas.** ¿La herramienta reduce misconceptions más que una clase equivalente sin ella? ¿El efecto
persiste a las cuatro semanas? ¿Se transfiere a un caso nuevo?

**Hipótesis.** H1: reducción mayor en el grupo con herramienta, con tamaño de efecto pequeño-medio.
H2: el efecto se mantiene en el post-test diferido. H3: mayor calibración de confianza (predicción de
aciertos y errores del modelo).

**Diseño.** Ensayo aleatorizado por aula (clúster) para evitar contaminación entre condiciones. Dos
brazos con idéntico contenido conceptual y distinta representación. Pre-test, post-test inmediato y
post-test diferido a 4 semanas. Análisis con modelos mixtos (intercepto aleatorio por aula) y
pre-registro con cálculo de potencia.

**Medidas.** Inventario de 1.1; tarea de predicción de la siguiente palabra y de fallos; calibración
(Brier score y brecha de sobreconfianza); transferencia; carga cognitiva percibida.

**Qué necesita.** Modo estudio (condiciones conmutables, escenario bloqueado, prompts fijados), registro
de sesión anónimo, enlace a cuestionarios, aprobación del comité de ética.

**Coste.** 9–18 meses. **Riesgo.** Medio: acceso a aulas, deserción, contaminación entre grupos y
resultado nulo.

**Salida.** Artículo de intervención + protocolo y materiales abiertos.

**Venue.** *AIED*, *L@S*, *Computers & Education*, *British Journal of Educational Technology*, *ACM TOCE*.

**Dependencias.** 1.1 validado; modo estudio implementado.

---

### 1.3 La ilusión de comprensión (línea de mayor impacto público)

**Pitch.** El hallazgo contraintuitivo: **mirar dentro aumenta la sensación de entender más de lo que
aumenta el entendimiento real**. Cuatro condiciones (solo texto, atención, neuronas, ambas), con doble
medida: comprensión percibida frente a capacidad de predecir la siguiente palabra y los fallos. Marco
teórico: ilusión de profundidad explicativa, sesgo de automatización, calibración de confianza y el
debate «la atención no es una explicación».

**Preguntas.** ¿La visualización calibra o infla la confianza? ¿Qué componente (atención o neuronas)
produce el efecto? ¿El aviso de truncación del top-8 modera la sobreinterpretación?

**Hipótesis.** H1: las condiciones visuales elevan la comprensión percibida más que la precisión real.
H2: la brecha confianza–precisión crece con la cantidad de información visual mostrada. H3: el aviso
explícito de truncación reduce la brecha (vínculo con 2.10).

**Diseño.** Entre sujetos, 4 brazos, mismo prompt y misma semilla, modo greedy. Tarea de predicción
antes de ver la salida real del modelo. n≈200–300 (poder para efectos pequeños-medios), online y
presencial. Pre-registro con hipótesis direccionales y análisis de equivalencia si el resultado es nulo.

**Medidas.** Comprensión percibida (1–7); tarea de explicación escrita codificada; precisión de
predicción; calibración (Brier, brecha de sobreconfianza); confianza en el modelo; intención de uso.

**Qué necesita.** Modo estudio con cuatro brazos y una tarea de predicción integrada; registro de
respuestas por estímulo.

**Coste.** 6–12 meses. **Riesgo.** Medio-alto: el diseño es delicado y un resultado nulo exige
reformulación, pero es publicable igualmente.

**Salida.** Artículo principal del programa + nota de divulgación + demo reproducible.

**Venue.** *CHI*, *CSCW*, *Public Understanding of Science*, *Patterns*, *Nature Machine Intelligence*
(perspective).

**Dependencias.** 1.1 para la medida de mitos; 2.10 como ensayo previo barato.

---

### 1.4 Polisemicidad explicada

**Pitch.** «Esta neurona responde a comillas, a listas y a nombres propios.» Demostrar visualmente que la
metáfora neurona = concepto es falsa, con activaciones reales, y medir si esa demostración corrige el
mito mejor que una explicación verbal. Es la línea más barata del programa y produce material de
divulgación con respaldo empírico.

**Preguntas.** ¿Cuántos contextos semánticamente distintos activan una misma neurona? ¿Verlo cambia la
creencia en el mito monosemántico?

**Hipótesis.** H1: las neuronas de mayor activación son polisémicas en la mayoría de los casos
explorados. H2: la demostración visual reduce el mito más que la explicación textual.

**Diseño.** Buscador de contextos sobre un corpus de prompts variados para localizar neuronas con
activación alta en dominios distintos. Codificación humana de contextos con dos codificadores y acuerdo
inter-evaluador. Mini-experimento de 2 condiciones (visual vs. texto) con n≈80.

**Medidas.** Número y diversidad de contextos por neurona; cambio de creencia; recuerdo a una semana.

**Qué necesita.** Script «cazador de neuronas» sobre el runner headless; captura existente.

**Coste.** 1–3 meses. **Riesgo.** Bajo; el riesgo es de novedad, no de ejecución.

**Salida.** Ensayo visual, demo, conjunto de contextos reutilizable y nota divulgativa.

**Venue.** Demo en *BlackboxNLP* o *CHI*; artículo corto; prensa universitaria.

**Dependencias.** Runner headless.

---

### 1.5 Atención del modelo y mirada humana en español

**Pitch.** ¿Se parece la atención del transformer a donde mira un humano cuando lee español? Une
interpretabilidad con psicolingüística y eye-tracking. La literatura de alineación atención–fijaciones
existe en inglés; en español está prácticamente vacía. Es la línea de mayor prestigio interdisciplinar y
también la más dependiente de terceros.

**Preguntas.** ¿Qué cabezas alinean con fijaciones y tiempos de lectura? ¿La alineación depende de la
capa? ¿Se explica por frecuencia, longitud o predictibilidad?

**Hipótesis.** H1: unas pocas cabezas alinean por encima de la línea base tras controlar posición,
frecuencia y longitud. H2: la alineación se concentra en capas medias.

**Diseño.** Corpus de fijaciones en español (público o recogido con un laboratorio colaborador).
Comparación de matrices de atención completas con duración y probabilidad de fijación, con controles y
baselines (surprisal, atención aleatoria).

**Medidas.** Correlación parcial, superioridad sobre baselines, análisis por cabeza y capa.

**Qué necesita.** Captura de atención **completa** (hoy solo top-8 de la última query); colaboración con
un laboratorio de psicolingüística; datos humanos.

**Coste.** 12–24 meses. **Riesgo.** Alto por dependencias externas y por la calidad del modelo pequeño.

**Salida.** Artículo interdisciplinar; posible tesis de maestría o doctorado.

**Venue.** *Cognitive Science*, *NAACL*, *Journal of Memory and Language*, *Brain and Language*.

**Dependencias.** Extensión de captura de atención; socio académico.

---

## Nivel 2 · Líneas adyacentes

Líneas más baratas que producen publicaciones propias, alimentan el programa bandera o abren la puerta a
I+D. No compiten por el mismo tiempo: se eligen **una o dos**, no todas.

### 2.6 Dinámica de entrenamiento con Pythia

**Pitch.** Pythia-410m publica 154 checkpoints entrenados con los mismos datos en el mismo orden. Eso
permite preguntar **cuándo** aparecen las neuronas especializadas y cómo evoluciona la esparsidad de la
MLP durante el preentrenamiento, sin hardware adicional.

**Preguntas.** ¿En qué punto del entrenamiento emerge la estructura de activaciones? ¿La esparsidad crece
de forma monótona o por fases? ¿Se estabiliza el ranking de neuronas más activas entre checkpoints?

**Hipótesis.** H1: existen transiciones de fase en métricas de activación, no un crecimiento suave.
H2: la estabilidad del top-k de neuronas aumenta con el entrenamiento.

**Diseño.** 10–20 checkpoints estratificados (log-espaciados al inicio, cada 10k pasos después) × 20–30
prompts fijos × 20 tokens, modo greedy. Métricas por capa: fracción near-zero, curtosis, entropía,
solapamiento del top-k entre checkpoints.

**Medidas.** Series temporales por capa y por checkpoint; intervalos de confianza por bootstrap sobre
prompts.

**Qué necesita.** Aceptar `revision`/`checkpoint_value` en el registro de modelos; runner headless a
Parquet.

**Coste.** 3–6 meses; los barridos completos corren en una noche.

**Riesgo.** Bajo. El riesgo es descriptivo: sin una hipótesis sobre el mecanismo, se queda en reporte.

**Venue.** *BlackboxNLP*, workshops de interpretabilidad, *TMLR*.

**Dependencias.** Cambios 1 y 2 de software.

---

### 2.7 Activación no es causalidad

**Pitch.** ¿Las neuronas más activas son las causalmente importantes? Ablacionar las 8 neuronas más
activas y 8 aleatorias de la misma capa, y medir la divergencia en la distribución del siguiente token.
Si el top-8 no supera al azar, es un resultado relevante y alineado con la literatura escéptica.

**Preguntas.** ¿La magnitud de activación predice el efecto causal? ¿Depende de la capa?

**Hipótesis.** H1: el efecto de ablacionar el top-8 supera al de neuronas aleatorias, pero con tamaño
pequeño. H2: la brecha es mayor en capas medias.

**Diseño.** 50 prompts × 2 capas × (8 top + 8 aleatorias emparejadas por magnitud) × 4 semillas. Métrica
principal: divergencia KL de la distribución del siguiente token; secundaria: cambio de texto.

**Medidas.** KL, cambio de entropía, tasa de cambio de token, intervalos por bootstrap.

**Qué necesita.** Exportación de logits; runner headless.

**Coste.** 3–6 meses (≈2–3 h de cómputo por barrido).

**Riesgo.** Medio: sin logits la métrica se degrada a «el texto cambió o no».

**Venue.** *BlackboxNLP*, *TMLR*, workshop de interpretabilidad.

**Dependencias.** Cambios 2 y 3 de software.

---

### 2.8 Meta-ciencia: replicar lo famoso

**Pitch.** Replicar a pequeña escala resultados conocidos (circuito IOI, induction heads, «neuronas de
X») variando prompt, semilla y muestreo, y reportar robustez. El campo discute activamente las ilusiones
de interpretabilidad; una replicación honesta vale más de lo que parece.

**Preguntas.** ¿Cuánto sobreviven estos hallazgos al cambiar el estímulo? ¿Qué decisiones metodológicas
los sostienen?

**Hipótesis.** H1: la identificabilidad de cabezas/circuitos cae con la variación de prompt. H2: parte
del efecto publicado depende de la selección de ejemplos.

**Diseño.** Protocolo de replicación pre-registrado; 3–5 conjuntos de prompts por fenómeno; análisis de
sensibilidad.

**Qué necesita.** Captura de atención completa y de todas las posiciones; runner headless.

**Coste.** 6–9 meses. **Riesgo.** Medio: puede percibirse como poco novedoso, aunque el momento del
campo lo favorece.

**Venue.** *BlackboxNLP*, *TMLR*, *Meta-Psychology*.

**Dependencias.** Cambios 2 y 6 de software.

---

### 2.9 Importancia de neuronas para poda (puente a I+D)

**Pitch.** ¿Qué fracción de neuronas MLP se puede apagar sin degradar la perplejidad? Mapas de
importancia por capa con muchas prompts. Es el ángulo transferible a eficiencia de inferencia y modelos
en el borde, sin GPU.

**Preguntas.** ¿La importancia es dispersa o distribuida? ¿Coincide con la magnitud de activación? ¿Es
estable entre dominios?

**Hipótesis.** H1: una fracción pequeña concentra la mayor parte del daño. H2: la importancia es más
estable en capas tardías.

**Diseño.** Barrido de ablación individual y acumulativa sobre N prompts; curva daño–fracción apagada;
validación en un conjunto de dominios distinto.

**Medidas.** Delta de perplejidad y de KL; área bajo la curva de daño.

**Qué necesita.** Logits; runner headless; protocolo de ablación por lotes.

**Coste.** 3–6 meses. **Riesgo.** Bajo.

**Venue.** Workshops de eficiencia, *EMNLP* (industry track), informe técnico con socio.

**Dependencias.** Cambios 2 y 3 de software.

---

### 2.10 HCI de la incertidumbre en la interfaz

**Pitch.** La herramienta ya hace algo poco común: avisa de que la atención está truncada al top-8,
distingue escala global de escala por capa y aclara que «fuera del top-8» no es cero. ¿Ese diseño reduce
la sobreinterpretación? Estudio de dos variantes de interfaz, con y sin esos avisos.

**Preguntas.** ¿Los avisos de truncación cambian la lectura de los mapas? ¿Reducen la confianza
injustificada?

**Hipótesis.** H1: sin avisos, los participantes atribuyen más significado a las celdas vacías. H2: los
avisos mejoran la calibración sin reducir la percepción de utilidad.

**Diseño.** Entre sujetos, 2 variantes, tareas de lectura de mapas y preguntas de interpretación. n≈80–120.

**Medidas.** Tasa de interpretaciones erróneas, calibración, tiempo de tarea, satisfacción.

**Qué necesita.** Bandera de condición en la interfaz; registro de eventos.

**Coste.** 3–6 meses. **Riesgo.** Bajo. Es el ensayo barato de 1.3 y produce un paper por sí solo.

**Venue.** *CHI*, *CSCW*, *IEEE VIS*.

**Dependencias.** Cambios 4 y 5 de software; puede ejecutarse antes de 1.3.

---

### 2.11 Analítica de aprendizaje

**Pitch.** Con registros de sesión (capa visitada, tiempo, ayudas abiertas, secuencia de exploración),
estudiar **cómo** exploran estudiantes de distintas carreras. Barato, descriptivo y alimenta el diseño de
1.2 y 1.3.

**Preguntas.** ¿Qué controles se usan y cuáles se ignoran? ¿La exploración predice aprendizaje?

**Hipótesis.** H1: la mayoría se concentra en la capa por defecto y no cambia de capa. H2: la
exploración de capas y la apertura de ayudas predicen la ganancia en el instrumento.

**Diseño.** Registro anónimo por sesión; análisis de secuencias y modelos mixtos con la ganancia como
variable dependiente.

**Medidas.** Eventos, tiempo por panel, profundidad de exploración, correlación con resultados.

**Qué necesita.** Registro de sesión a Parquet con consentimiento.

**Coste.** 2–4 meses. **Riesgo.** Bajo; sin pregunta teórica se queda en reporte de uso.

**Venue.** *L@S*, *Journal of Learning Analytics*.

**Dependencias.** Cambio 5 de software.

---

### 2.12 Conjunto curado de ejemplos verificados

**Pitch.** Publicar una colección de «esta neurona/cabeza hace esto» en modelos pequeños, verificada con
controles y varias semillas. Poco novedosa, pero muy usada por docentes y por quienes empiezan en
interpretabilidad; buena moneda de cambio institucional y base de la guía docente.

**Preguntas.** ¿Qué ejemplos son estables y reproducibles? ¿Cómo se documenta su verificación?

**Diseño.** Protocolo de verificación (multi-prompt, multi-semilla, control aleatorio); ficha por
ejemplo; revisión por pares internos.

**Medidas.** Tasa de replicación de cada ejemplo; cobertura por modelo y capa.

**Qué necesita.** Runner headless y plantilla de ficha.

**Coste.** 3 meses. **Riesgo.** Bajo (bajo impacto académico, alto uso).

**Venue.** Recurso abierto, demo, *Journal of Open Source Education*.

**Dependencias.** Cambio 2 de software.

---

### 2.13 Multilingüismo en modelos pequeños (vigilar, no ejecutar aún)

**Pitch.** ¿Hay neuronas o cabezas específicas de idioma en un modelo de 0,5B? Atractivo regionalmente,
pero el modelo es demasiado débil en español y portugués: la señal se confunde con ruido y el efecto
puede no ser atribuible. Se mantiene como línea de vigilancia hasta contar con un modelo mayor o un
socio con GPU.

**Preguntas.** ¿La ablación de una neurona afecta de forma desproporcionada a un idioma?

**Qué necesita.** Un modelo instruct de al menos 1.5–3B; por tanto, hardware que hoy no está disponible.

**Coste.** Alto para el retorno actual. **Decisión.** No iniciar; revisar si cambia el hardware o
aparece una colaboración.

---

## Comparativa

| # | Línea | Impacto | Esfuerzo | Software nuevo | Hardware | Primera salida |
|---|---|---|---|---|---|---|
| 1.1 | Inventario de mitos | Alto | Medio | Ninguno | Ninguno | 6 meses |
| 1.2 | Intervención en aulas | Alto | Alto | Modo estudio | Ninguno | 12–18 meses |
| 1.3 | Ilusión de comprensión | Muy alto | Alto | Modo estudio | Ninguno | 9–12 meses |
| 1.4 | Polisemicidad explicada | Medio | Bajo | Runner | Ninguno | 3 meses |
| 1.5 | Atención y mirada humana | Muy alto | Muy alto | Atención completa | Socio + datos | 18–24 meses |
| 2.6 | Dinámica Pythia | Alto | Medio | Checkpoints + runner | Ninguno | 6 meses |
| 2.7 | Activación vs. causalidad | Alto | Medio | Logits + runner | Ninguno | 6 meses |
| 2.8 | Meta-ciencia / réplica | Medio-alto | Medio | Atención completa | Ninguno | 6–9 meses |
| 2.9 | Poda / importancia | Medio (I+D) | Medio | Logits + runner | Ninguno | 6 meses |
| 2.10 | HCI de incertidumbre | Medio-alto | Bajo | Condiciones + logs | Ninguno | 4–6 meses |
| 2.11 | Analítica de aprendizaje | Bajo-medio | Bajo | Logs | Ninguno | 3 meses |
| 2.12 | Ejemplos verificados | Bajo | Bajo | Runner | Ninguno | 3 meses |
| 2.13 | Multilingüismo | Medio | Alto | — | Modelo mayor | — |

**Lectura de la tabla.** Las líneas 1.1, 1.4 y 2.10 no dependen de código y deberían empezar ya. Las
líneas 2.6–2.9 comparten la misma infraestructura (runner + logits + checkpoints): se implementa una vez
y se explotan en varias publicaciones. Las líneas 1.2, 1.3 y 1.5 dependen de personas y de terceros, no
de cómputo.

## Hoja de ruta (18 meses)

| Trimestre | Foco | Entregable | Puerta de decisión |
|---|---|---|---|
| T1 (0–3) | 1.1 borrador + 1.4 | 40 ítems, 20 contextos polisémicos | ¿El instrumento discrimina en el piloto? |
| T2 (3–6) | 1.1 validación + 2.10 | Instrumento validado; estudio HCI | ¿Hay efecto de los avisos? Si no, rediseñar |
| T3 (6–9) | 1.3 piloto + espinazo técnico (2.6 o 2.7) | Piloto n≈30; primer barrido Pythia | ¿La brecha confianza–precisión aparece? |
| T4 (9–12) | 1.3 principal + 2.6/2.7 | Artículo 1.3 pre-registrado y ejecutado | ¿Publicable tal cual o requiere segundo experimento? |
| T5 (12–18) | 1.2 RCT + 1.5 si hay socio | Protocolo ético, pre-registro, recogida | ¿Acceso a aulas suficiente? |

**Regla de capacidad.** Una persona no sostiene más de **dos frentes** a la vez: uno humano (1.x) y uno
técnico (2.x). Todo lo demás espera.

## Cambios de software necesarios

Ninguno requiere reescribir el núcleo. Se ordenan por retorno.

| # | Cambio | Desbloquea | Esfuerzo |
|---|---|---|---|
| 1 | Aceptar `revision`/`checkpoint_value` en `MODEL_REGISTRY` | 2.6, 2.8 | Bajo |
| 2 | Runner headless (cliente WebSocket por lotes → Parquet/JSONL con semilla, versión y hash) | 1.4, 2.6–2.9, 2.12 | Medio |
| 3 | Exportar logits del siguiente token | 2.7, 2.9, 1.2, 1.3 | Medio |
| 4 | Modo estudio: condiciones conmutables y escenario bloqueado (modelo, greedy, semilla, prompts) | 1.2, 1.3, 2.10 | Medio |
| 5 | Registro de sesión anónimo y consentimiento | 1.2, 2.10, 2.11 | Bajo |
| 6 | Captura de atención completa (todas las posiciones) | 1.5, 2.8 | Alto |

**No se necesita** hook de residual stream, SAEs ni gradients para ninguna línea de este plan.

## Estándares metodológicos obligatorios

- **Pre-registro** en OSF para todo estudio con seres humanos, con hipótesis direccionales y plan de
  análisis.
- **Controles aleatorios** emparejados por magnitud en toda afirmación causal sobre neuronas.
- **Semilla fija y modo greedy** en estímulos de estudios humanos; varias semillas en afirmaciones
  mecanicistas.
- **Nunca** afirmar «la neurona de X» a partir de un prompt ni de una generación.
- **Declarar** el truncado al top-8, la captura de última posición y el límite de 512 tokens en cada
  figura y artículo.
- **Reportar** tamaño de efecto e intervalos de confianza, no solo valores p.
- **Registrar** versión de librerías, hardware y commit del repositorio en cada ejecución.
- **Distinguir** análisis exploratorio de confirmatorio; los barridos exploratorios se etiquetan como
  tales.
- **Datos abiertos** cuando el consentimiento lo permita, con licencia independiente de la del software.

## Riesgos y mitigaciones

| Riesgo | Probabilidad | Mitigación |
|---|---|---|
| Resultado nulo en 1.3 o 1.2 | Media | Pre-registrar también la interpretación del nulo; publicar como equivalencia o como rediseño |
| Demora del comité de ética | Alta | Someter el protocolo en T2, no en T4 |
| Acceso insuficiente a aulas | Media | Acordar con 2–3 facultades antes de pre-registrar; incluir muestra online |
| Contaminación entre condiciones | Media | Aleatorización por aula, no por estudiante |
| Modelo pequeño produce señal ruidosa | Media | Fijar prompts verificados; reportar sensibilidad; evitar 2.13 |
| Una sola persona | Alta | Dos frentes máximo; publicar 1.1 y 1.4 primero, que no dependen de infraestructura |
| Sobreafirmación de resultados | Media | Revisión interna con controles; sección explícita de limitaciones |
| Licencia CC BY-NC bloquea I+D | Media | Decidir antes de firmar convenios; licencia separada para entregables |

## Ética, datos y licencia

- **Consentimiento informado** y aprobación del comité de ética institucional antes de cualquier
  recogida.
- **Minimización de datos**: logs sin texto libre identificable; identificadores de sesión aleatorios.
- **Prompts curados**: nada de datos personales de estudiantes en las capturas.
- **Publicación**: el software es CC BY-NC 4.0; los datos e instrumentos pueden licenciarse por separado
  (por ejemplo, CC BY 4.0) para facilitar su reutilización.
- **Transparencia**: declarar en cada artículo que la herramienta no entrena ni modifica el modelo.

## Venues de salida

- **Educación**: *Computers & Education*, *British Journal of Educational Technology*, *AIED*, *L@S*,
  *ACM TOCE*, *International Journal of STEM Education*.
- **HCI**: *CHI*, *CSCW*, *IEEE VIS*, *International Journal of Human-Computer Studies*.
- **Interpretabilidad**: *BlackboxNLP*, workshops de NeurIPS/ICML, *TMLR*.
- **Interdisciplinar / impacto**: *Public Understanding of Science*, *Patterns*, *Nature Machine
  Intelligence* (perspective), *Cognitive Science*.
- **Regional**: congresos y revistas de la sociedad científica local, como primera validación y
  visibilidad interna.

## Decisiones abiertas

1. **Facultades socias** para 1.2: ¿medicina, derecho, periodismo, educación, ingeniería? Se necesitan al
   menos dos, no técnicas.
2. **Alcance del instrumento**: ¿solo español o versión bilingüe desde el inicio? La bilingüe duplica el
   trabajo de validación pero multiplica la citación.
3. **Socio de psicolingüística** para 1.5: ¿existe un laboratorio con eye-tracking y corpus en español?
4. **Espinazo técnico**: ¿2.6 (Pythia) o 2.7 (causalidad)? Se elige uno; 2.6 es más barato y más
   narrativo, 2.7 es más contundente metodológicamente.
5. **Financiación**: agencia nacional, fondo de innovación educativa, cooperación regional, o recursos
   propios. El plan está diseñado para arrancar sin financiación.
6. **Cultura de publicación**: ¿revistas de educación (más lentas, más citadas en el área) o conferencias
   de HCI/IA (más rápidas, más visibles)? Afecta el calendario de T3–T5.

## Referencias de partida

Lista orientativa para arrancar la revisión; verificar metadatos y versiones antes de citar.

- Biderman et al. (2023). *Pythia: A Suite for Analyzing Large Language Models Across Training and
  Scaling*. ICML.
- Wang et al. (2022). *Interpretability in the Wild: a Circuit for Indirect Object Identification in
  GPT-2 small*.
- Olsson et al. (2022). *In-context Learning and Induction Heads*.
- Elhage et al. (2022). *Toy Models of Superposition*.
- Jain & Wallace (2019). *Attention is not Explanation*.
- Wiegreffe & Pinter (2019). *Attention is not not Explanation*.
- Rozenblit & Keil (2002). *The Misunderstood Limits of Folk Science: An Illusion of Explanatory Depth*.
- Chi (2008). *Three Types of Conceptual Change*.
- diSessa (2006). *A History of Conceptual Change Research*.
- Epley, Waytz & Cacioppo (2007). *On Seeing Human: A Three-Factor Theory of Anthropomorphism*.
- Lee & See (2004). *Trust in Automation: Designing for Appropriate Reliance*.
- Parasuraman & Riley (1997). *Humans and Automation: Use, Misuse, Disuse, Abuse*.
- Miller (2019). *Explanation in Artificial Intelligence: Insights from the Social Sciences*.
- Lipton (2018). *The Mythos of Model Interpretability*.
- Eberle et al. (2022). Trabajos sobre alineación entre atención de transformers y movimientos oculares
  humanos.
- UNESCO (2024). *AI Competency Framework for Students*.
- Reglamento (UE) 2024/1689 (AI Act), obligaciones de transparencia.
- MIT Technology Review (2026). *10 Breakthrough Technologies*: interpretabilidad mecanicista.

## Qué no incluye este plan

Se documentan aquí para evitar reabrirlos sin una razón nueva:

- **SAEs y diccionarios de features.** Corriente dominante, pero exige hook de residual, inferencia SAE y
  compite con laboratorios con GPU. No aporta a la ventaja del proyecto.
- **Circuitos y attribution patching.** Requieren atención completa, todas las posiciones y gradientes;
  posibles a escala GPT-2 en CPU, pero lentos y con reescritura del núcleo.
- **Steering y dirección de rechazo.** Poco atribuible en modelos de 0,5B.
- **Seguridad de modelos frontera y scaling laws.** Fuera de alcance por hardware y por pregunta.
- **Multilingüismo como línea principal.** Se mantiene como vigilancia (2.13).

## Relación con la documentación existente

| Documento | Relación |
|---|---|
| [README.md](./README.md) | Capacidades y limitaciones de la herramienta que este plan usa como instrumento |
| [docs/guia-docente.md](./docs/guia-docente.md) | Actividades ya verificadas; fuente de ítems para 1.1 y de prompts para 1.4 |
| [docs/guion-video.md](./docs/guion-video.md) | Material de divulgación; base del brazo «texto» de 1.3 |
| [NEXT_STEPS.md](./NEXT_STEPS.md) (secciones superiores) | Estado del producto; este plan no reabre su alcance |
| [NEXT_STEPS.md](./NEXT_STEPS.md) | Detalle técnico de las mejoras ya implementadas |

Este plan **no modifica** el alcance del producto descrito en las secciones superiores de este documento: los cambios de software
listados son extensiones para investigación, no requisitos del visualizador.
