# GCPDS-RFML-MCP

Servidor MCP (Model Context Protocol) y núcleo científico desacoplado para importar, caracterizar y procesar señales RF I/Q (GNU Radio / SigMF), construir arquitecturas CNN configurables de forma declarativa, entrenar modelos en PyTorch mediante workers persistentes, evaluar métricas por clase y SNR, optimizar hiperparámetros con Optuna y exportar artefactos reproducibles (PyTorch, código autónomo, Jupyter Notebook y ONNX).

El núcleo computacional (`rfml_mcp.core`) es completamente independiente del transporte MCP y no requiere claves API ni acceso a un LLM para ejecutarse desde CLI o Python.

---

## Arquitectura del software

```
src/rfml_mcp/
  server.py                 # Servidor MCP STDIO (FastMCP, logs a stderr, MPLBACKEND=Agg)
  cli.py                    # CLI sobre las mismas funciones de core/
  schemas/                  # Contratos Pydantic estrictos (extra="forbid") y perfil del curso
  storage/                  # Sandboxing workspace, escrituras atómicas, SQLite WAL, hashes SHA-256
  tools/                    # Envoltorios MCP delgados con sobre normalizado ToolResponse/ToolErrorResponse
  core/
    environment.py          # Validación de entorno, recursos, micro-benchmark y determinismo
    signals/                # Loaders (SigMF/NPZ/NPY/raw/HDF5/CSV), pipeline DSP, plots y generador RF de referencia
    gnuradio/               # Adaptador de workspace compartido e inspección de contratos MCP externos
    datasets/               # Particionado estricto por sesión antes de ventanear, normalización, balanceo, DataLoader
    models/                 # Registro permitido CNN1D/2D, builder con preflight meta, 7 plantillas, codegen
    training/               # Motor PyTorch, checkpoints atómicos SHA-256, worker en subproceso, resume y ablación
    evaluation/             # Métricas por clase/SNR, baseline DSP, latencia, diagnóstico, comparación y gráficas PNG
    optimization/           # Estudios Optuna acotados sobre partición de validación
    export/                 # Exportación ONNX, verificación de paridad ORT, código autónomo, notebook y bundle
configs/                    # Perfiles y arquitecturas base
examples/                   # Ejemplos de manifiestos, configuración de clientes MCP y resultados medidos
gnuradio_examples/          # Flowgraph .grc y script Python reproducibles para GNU Radio
scripts/                    # Script integral de demostración E2E
tests/                      # Suite de pruebas unitarias, integración, STDIO MCP, ONNX, notebooks y E2E
```

---

## Instalación (Linux Ubuntu/Debian)

El proyecto utiliza exclusivamente un entorno virtual `.venv` (Python >= 3.11; verificado en Python 3.14.4).

### Instalación automática
```bash
./install.sh
# Opcionalmente, para instalar también GNU Radio en el sistema (requiere sudo):
./install.sh --with-gnuradio
```

### Instalación manual paso a paso
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install 'torch>=2.5,<3' 'torchaudio>=2.5,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[rf,export,optimize,streaming,torchsig,dev]'
# Alternativa equivalente con requirements.txt:
# python -m pip install -r requirements.txt && python -m pip install -e . --no-deps
python -m pip check
```

> **Nota sobre GPU NVIDIA:** Si se dispone de GPU compatible, instalar PyTorch CUDA oficial en un entorno limpio según `nvidia-smi` en lugar del wheel CPU. GNU Radio vive separado en el Python del sistema (`/usr/bin/python3`) y nunca se instala dentro de `.venv`.

---

## Inicio rápido

### 1. Verificar entorno, pruebas y linter
```bash
./test.sh
```

### 2. Ejecutar el experimento de demostración completo (BPSK, QPSK, QAM16, QAM64)
```bash
./run_demo.sh
```

### 3. Uso rápido por CLI
```bash
.venv/bin/python -m rfml_mcp.cli environment
.venv/bin/python -m rfml_mcp.cli validate configs/compact_cnn.json
.venv/bin/python -m rfml_mcp.cli layers
.venv/bin/python -m rfml_mcp.cli templates
```

### 4. Iniciar el servidor MCP (STDIO) y registrar clientes
```bash
./run_mcp.sh
```

Para **Codex CLI**:
```bash
./register_codex.sh
```
O mediante configuración TOML/JSON (ver `examples/codex_config.example.toml`, `examples/mcp_client.example.json` y `examples/claude_code_mcp.example.json`), reemplazando rutas absolutas si el proyecto se mueve de directorio.

Para inspeccionar herramientas interactivamente con **MCP Inspector** (requiere Node.js/npx):
```bash
npx -y @modelcontextprotocol/inspector "$PWD/.venv/bin/python" -m rfml_mcp.server
```

---

## Referencia completa de herramientas MCP (66 herramientas)

Todas las herramientas devuelven un sobre JSON normalizado:
- Éxito: `{"ok": true, "schema_version": "1.0", "data": {...}, "warnings": [...], "artifact_refs": [...]}`
- Error: `{"ok": false, "schema_version": "1.0", "error": {"code": "...", "message": "...", "field": "...", "retryable": false}, "warnings": [...]}`

| Categoría | Herramienta | Propósito principal |
|---|---|---|
| **Entorno** | `environment_validate` | Versiones Python/PyTorch/paquetes, CUDA y `RFML_WORKSPACE` |
| | `environment_resources` | Núcleos CPU, RAM disponible, disco libre y memoria GPU |
| | `environment_benchmark` | Micro-benchmark Conv1d forward/backward en CPU o GPU |
| | `environment_determinism` | Compara dos ejecuciones con la misma semilla |
| **Señales y GNU Radio** | `signal_import` | Importa SigMF, NPZ, NPY, raw IQ, HDF5 o CSV dentro del workspace |
| | `signal_list` | Lista capturas registradas con filtros y paginación |
| | `signal_inspect` | Inspecciona forma, dtype, potencia y metadatos por `capture_id` o ruta |
| | `signal_statistics` | Potencia, offset DC, crest factor, clipping y pico PSD Welch |
| | `signal_plot` | Genera gráficas PNG (`time_iq`, `constellation`, `psd`, `spectrogram`, `all`) |
| | `signal_validate` | Verifica integridad SHA-256, finitud y metadatos físicos |
| | `gnuradio_status` | Verifica disponibilidad de GNU Radio en sistema y capturas compartidas |
| | `gnuradio_import_workspace` | Descubre e importa lotes SigMF o File Sinks con manifiesto |
| | `gnuradio_inspect_mcp_contract` | Inspecciona un `tools/list` real de un MCP externo de GNU Radio |
| | `signal_generate_synthetic` | Genera capturas SigMF de referencia etiquetadas (`synthetic_reference_rf`) |
| **Datasets** | `dataset_create` | Crea dataset versionado con partición por sesión previa al ventaneo |
| | `dataset_window` | Nueva revisión cambiando longitud de ventana, salto (`hop`) y `tail_policy` |
| | `dataset_split` | Nueva revisión con otras fracciones o estrategia por sesión |
| | `dataset_normalize` | Normalización `joint_power` (preserva potencia original), `standard_train` o `none` |
| | `dataset_balance` | Balanceo exclusivo en `train` (`class_weights`, `oversample_train`, `undersample_train`) |
| | `dataset_summary` | Resumen de tamaños, clases, conteo por SNR y hashes |
| | `dataset_validate` | Verifica ausencia de fuga por sesión y por hash SHA-256 de ventanas |
| | `dataset_export` | Exporta particiones en formato NPZ o HDF5 |
| | `pipeline_validate` | Validación semántica completa del pipeline de datos y augmentations |
| | `pipeline_benchmark` | Mide throughput del `DataLoader` PyTorch |
| **Representaciones y DSP** | `representation_configure` | Cambia entre `iq`, `amplitude_phase`, `fft` y `stft` en nueva revisión |
| | `representation_compare` | Compara runs con distintas representaciones sobre particiones pareadas |
| | `stft_configure` | Configura espectrograma STFT two-sided (`n_fft`, `hop_length`, `window`, `scale`) |
| | `augmentation_configure` | Configura augmentations físicas exclusivas de `train` (fase, CFO, ganancia, AWGN, IQ imbalance, multipath) |
| | `augmentation_verify` | Verifica finitud, cotas físicas e inmutabilidad de validación/test |
| **Arquitecturas** | `model_list_layers` | Lista capas permitidas, familias (`1d`/`2d`/`shared`/`extension_1d`) y parámetros |
| | `model_list_templates` | Lista las 7 plantillas configurables (`CompactCNN1D`, `CustomCNN1D`, `RadioMLCNN`, `SpectrogramCNN2D`, `ResNet1D`, `DepthwiseCNN1D`, `DilatedCNN1D`) |
| | `model_create` | Construye, valida e registra un `model_id` inmutable desde JSON/YAML o plantilla |
| | `model_modify` | Aplica parche tipado (`update_params`, `add_layer`, `remove_layer`, `replace_layer`) creando nueva revisión |
| | `model_add_layer` | Inserta capa en posición específica generando nuevo `model_id` |
| | `model_remove_layer` | Elimina capa por `layer_id` generando nuevo `model_id` |
| | `model_validate` | Preflight meta, inferencia de dimensiones, campo receptivo, presupuesto y forward sin entrenar |
| | `model_summary` | Resumen de arquitectura, formas capa por capa, parámetros y MACs |
| | `model_estimate_cost` | Estima parámetros, MACs/batch, peso en MB y memoria de activaciones/entrenamiento |
| | `model_generate_code` | Genera código fuente PyTorch autónomo (`model.py`) |
| | `model_export` | Despachador de exportación (`onnx`, `bundle`, `code`, `weights`) |
| **Entrenamiento** | `training_configure` | Valida compatibilidad dataset/modelo, dispositivo y presupuesto -> `experiment_config_id` |
| | `training_run` | Lanza worker independiente en subproceso con `idempotency_key` |
| | `training_status` | Consulta estado (`QUEUED`/`RUNNING`/`COMPLETED`/`CANCELLED`/`FAILED`/`TIMED_OUT`), época, métricas y ETA |
| | `training_stop` | Solicita detención cooperativa guardando checkpoint consistente |
| | `training_resume` | Reanuda desde checkpoint verificado SHA-256 creando nuevo `run_id` vinculado |
| | `training_overfit_check` | Prueba rápida sobre un batch para verificar descenso de pérdida y gradientes finitos |
| | `training_report` | Historial por época, IDs de checkpoints y artefactos del run |
| | `training_ablation` | Ejecuta ablaciones controladas de un solo factor sobre particiones congeladas |
| **Evaluación** | `evaluation_run` | Evalúa sobre `validation` (bloquea `test` salvo `final_test_authorized=true`), incluye baseline DSP y gráficas |
| | `evaluation_confusion_matrix` | Devuelve matriz de confusión y métricas por clase |
| | `evaluation_snr` | Desglose de accuracy y macro-F1 por nivel de SNR con tamaño muestral `n` |
| | `evaluation_compare` | Compara múltiples runs verificando equivalencia de `split_hash` |
| | `evaluation_latency` | Mide latencia real de inferencia (`p50_ms`, `p95_ms`, muestras/s) |
| | `evaluation_errors` | Pagina ejemplos mal clasificados con confianza, SNR y `session_id` |
| | `evaluation_diagnose` | Reglas diagnósticas basadas en evidencia (overfit, underfit, anomalías de split) |
| **Optimización (Optuna)** | `optimization_create` | Crea estudio Optuna respaldado en SQLite con espacio de búsqueda tipado |
| | `optimization_run` | Ejecuta búsqueda acotada optimizando métrica de validación (`test` bloqueado) |
| | `optimization_status` | Consulta estado y conteo de trials (`complete`, `pruned`, `fail`) |
| | `optimization_best` | Devuelve el mejor trial y su configuración |
| | `optimization_stop` | Solicita detención cooperativa del estudio |
| | `optimization_report` | Genera informe estructurado en JSON y Markdown |
| **Exportación** | `model_export_onnx` | Exporta `model.onnx` y contrato `onnx_contract.json` verificando paridad |
| | `model_verify_parity` | Compara logits PyTorch eval vs ONNX Runtime (`atol`, `rtol`, `batch=1` y lote) |
| | `experiment_export` | Exporta carpeta autocontenida completa con código, notebook, ONNX y manifiesto SHA-256 |
| | `notebook_generate` | Genera `experiment.ipynb` pedagógico y reproducible sin MCP |
| | `code_generate` | Genera `model.py`, `train.py` e `inference.py` ejecutables fuera del MCP |

---

## Perfiles de presupuesto y parámetros configurables

Por defecto aplica el perfil **`course`** (alineado con GCPDS-Syntropy, `configs/course_profile.json`):
- `max_parameters`: `250000`
- `max_runtime_seconds`: `7200`
- `max_batch_size`: `256`
- `max_epochs`: `20`
- `max_concurrent_runs`: `1`
- `max_window_length`: `4096`
- `max_layers`: `32`

Para experimentos ampliados se puede indicar `profile="experimental"`, sujeto igualmente a cotas explícitas de seguridad y memoria.

---

## Constructor dinámico de CNN y plantillas

El constructor declarativo acepta JSON o YAML (sin `eval`/`exec` ni imports dinámicos):
- **Capas 1D:** `Conv1d`, `SeparableConv1d`, `ResidualBlock1d` (con proyección 1x1 automática), `BatchNorm1d`, `MaxPool1d`, `AvgPool1d`, `AdaptiveAvgPool1d`, y extensión `ComplexConv1d`.
- **Capas 2D:** `Conv2d`, `ResidualBlock2d`, `BatchNorm2d`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`, `Dropout2d`.
- **Capas compartidas:** `GroupNorm`, `LayerNorm`, `ReLU`, `LeakyReLU`, `GELU`, `SiLU`, `Tanh`, `Dropout`, `Flatten`, `Linear`.
- **Inicialización y congelación por capa:** `init` (`default`, `kaiming_normal`, `kaiming_uniform`, `xavier_normal`, `xavier_uniform`, `orthogonal`) y `trainable: true|false`.

Ejemplo de arquitectura JSON (`configs/compact_cnn.json`, 11,044 parámetros para `[2, 128] -> 4` clases):
```json
{
  "name": "compact_cnn",
  "input_shape": [2, 128],
  "num_classes": 4,
  "layers": [
    {"type": "Conv1d", "out_channels": 32, "kernel_size": 7, "padding": 3},
    {"type": "ReLU"},
    {"type": "Conv1d", "out_channels": 64, "kernel_size": 5, "padding": 2},
    {"type": "ReLU"},
    {"type": "AdaptiveAvgPool1d", "output_size": 1},
    {"type": "Flatten"},
    {"type": "Linear", "out_features": 4}
  ]
}
```

---

## Integración con GNU Radio

1. **Intercambio por workspace compartido (`RFML_WORKSPACE`):** GNU Radio escribe pares SigMF (`.sigmf-meta` + `.sigmf-data`) o archivos binarios acompañados de `.manifest.json` en `workspace/captures/`.
2. **Ejemplos incluidos:** `gnuradio_examples/generate_modulations_gr.py` y `gnuradio_examples/modulations_demo.grc` permiten generar capturas reales cuando GNU Radio está instalado en el sistema (`/usr/bin/python3`).
3. **Contrato MCP externo:** `gnuradio_inspect_mcp_contract` valida los nombres reales expuestos por `tools/list` de un servidor MCP de GNU Radio antes de invocarlo.
4. **Alternativa verificable cuando falta GNU Radio:** `signal_generate_synthetic` genera sesiones SigMF independientes etiquetadas explícitamente como `source="synthetic_reference_rf"`.

---

## Solución de problemas

- **Error `Path escapes workspace root`:** todas las rutas de archivo deben ser relativas dentro de `RFML_WORKSPACE` (sin `..`, rutas absolutas ni symlinks hacia el exterior).
- **Error `At least 3 independent sessions per class`:** asegúrate de importar al menos 3 `session_id` distintas por clase para dividir `train`/`validation`/`test` sin fuga temporal.
- **Error `Test split is locked`:** `split="test"` exige `final_test_authorized=True` explícito una vez finalizada la selección del modelo en validación.
- **Error `Requested device='cuda' but CUDA is not available`:** usa `device="auto"` o `"cpu"` en máquinas sin GPU NVIDIA.
- **Warnings de caché Matplotlib:** asegúrate de definir `MPLCONFIGDIR=/tmp/rfml_mplconfig` (ya configurado por `run_mcp.sh`, `test.sh` y `server.py`).

---

## Referencias técnicas

Ver listado completo en [`docs/07_referencias.md`](docs/07_referencias.md):
- GCPDS-Syntropy (`dramirezbe/GCPDS-Syntropy`)
- Model Context Protocol Python SDK (`v1.x`, FastMCP STDIO)
- SigMF Specification (`sigmf`)
- O'Shea et al. (2016), *Convolutional Radio Modulation Recognition Networks* (`arXiv:1602.04105`)
- PyTorch, Optuna, ONNX & ONNX Runtime

---

## Limitaciones reales actuales

- **GNU Radio:** en el entorno de verificación actual (`NO_GNURADIO`), los scripts `gnuradio_examples/` están listos y documentados, pero su ejecución en vivo requiere un host con `gnuradio` instalado; la demostración ejecutada usa `synthetic_reference_rf`.
- **GPU / CUDA:** la verificación en este equipo se realizó íntegramente en CPU (`torch==2.15.0+cpu`); la ruta AMP/CUDA está implementada pero no ejecutada en hardware NVIDIA en este entorno.
- **Extensiones V3 (streaming ZeroMQ / tiempo real en Raspberry Pi):** el contrato está documentado en `docs/03_contrato_datos.md`, pero el servidor actual se enfoca en flujo offline por archivos, entrenamiento, Optuna, evaluación y exportación ONNX/bundle.
- **Paquetes opcionales externos (`torchsig`, `mlflow`, `pyzmq`):** no se instalaron en `.venv` para preservar compatibilidad limpia con Python 3.14; la trazabilidad local se resuelve completamente con SQLite WAL y manifiestos SHA-256.
