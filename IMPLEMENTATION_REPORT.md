# Informe de Implementación — GCPDS-RFML-MCP

## 1. Funcionalidades implementadas

1. **Esquemas y seguridad (`src/rfml_mcp/schemas/`, `src/rfml_mcp/storage/`)**:
   - Modelos Pydantic estrictos (`extra="forbid"`) para señales, datasets, arquitecturas, parches, entrenamiento, evaluación, Optuna y exportación.
   - Perfil por defecto `course` (250,000 parámetros, 7,200 s, batch <= 256, épocas <= 20, 1 ejecución concurrente) y perfil `experimental` explícito.
   - Sandboxing estricto en `RFML_WORKSPACE` (`safe_path` bloquea traversal, rutas absolutas y escapes por symlink), protección contra zip-bomb en NPZ y prohibición de `allow_pickle=True`.
   - Registro persistente en SQLite WAL (`rfml_registry.sqlite3`) con tablas `captures`, `datasets`, `models`, `experiment_configs`, `runs`, `evaluations`, `studies`, `artifacts`, `jobs`, claves de idempotencia y verificación SHA-256 de artefactos.

2. **Ingesta de señales, DSP e integración GNU Radio (`src/rfml_mcp/core/signals/`, `src/rfml_mcp/core/gnuradio/`, `gnuradio_examples/`)**:
   - Carga validada de formatos `SigMF` (`.sigmf-meta`/`.sigmf-data`), `NPZ`, `NPY`, binarios `raw` (exigiendo `dtype`, `sample_rate_hz` y `session_id` explícitos), `HDF5` y `CSV`.
   - Pipeline DSP: conversión `[N, 2, L]` float32 (I en canal 0, Q en canal 1), normalización por potencia conjunta preservando `original_power`, remuestreo polifásico antialiasing (`scipy.signal.resample_poly`), representación amplitud-fase, FFT, STFT two-sided log-power y augmentations físicas exclusivas de entrenamiento (rotación de fase, CFO, ganancia, AWGN calibrado, desequilibrio IQ y multitrayectoria).
   - Generador RF de referencia `synthetic_reference_rf` para `BPSK`, `QPSK`, `QAM16` y `QAM64` con filtro RRC y AWGN calibrado.
   - Adaptador de workspace compartido GNU Radio (`discover_shared_captures`, `import_gnuradio_bundle`, `inspect_external_mcp_tools`) y ejemplos reproducibles (`gnuradio_examples/generate_modulations_gr.py`, `gnuradio_examples/modulations_demo.grc`).

3. **Datasets sin fuga y DataLoader (`src/rfml_mcp/core/datasets/`)**:
   - División estricta por `session_id` (estratificada por clase/SNR o aleatoria) **antes** de ventanear capturas continuas; rechazo explícito cuando una clase posee menos de 3 sesiones independientes o existen hashes duplicados entre particiones.
   - Revisiones inmutables (`dataset_window`, `dataset_split`, `dataset_normalize`, `dataset_balance`, `representation_configure`, `stft_configure`, `augmentation_configure`).
   - Balanceo aplicado únicamente al conjunto `train`.

4. **Constructor dinámico de CNN y generación de código (`src/rfml_mcp/core/models/`)**:
   - Registro explícito sin `eval`/`exec`: `Conv1d`, `SeparableConv1d`, `ResidualBlock1d`, `BatchNorm1d`, `MaxPool1d`, `AvgPool1d`, `AdaptiveAvgPool1d`, `Conv2d`, `ResidualBlock2d`, `BatchNorm2d`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`, `Dropout2d`, `GroupNorm`, `LayerNorm`, `ReLU`, `LeakyReLU`, `GELU`, `SiLU`, `Tanh`, `Dropout`, `Flatten`, `Linear` y extensión `ComplexConv1d`.
   - Soporte JSON y YAML, inferencia automática de canales/características de entrada, rechazo de `Softmax`/`LogSoftmax` previo a `CrossEntropyLoss`, preflight en dispositivo `meta`, cálculo de parámetros, MACs, campo receptivo 1D y memoria estimada.
   - 7 plantillas configurables: `CompactCNN1D`, `CustomCNN1D`, `RadioMLCNN`, `SpectrogramCNN2D`, `ResNet1D`, `DepthwiseCNN1D` y `DilatedCNN1D`.
   - Parches tipados inmutables (`model_modify`, `model_add_layer`, `model_remove_layer`) y generador `model.py` autónomo (`RFMLModel(nn.Sequential)`).

5. **Motor de entrenamiento PyTorch y worker aislado (`src/rfml_mcp/core/training/`)**:
   - Subproceso independiente (`python -m rfml_mcp.core.training.worker`) con `stdin=DEVNULL`, salida redirigida a `worker.log`, heartbeat en SQLite, recuperación de jobs huérfanos, detención cooperativa y reanudación determinista desde checkpoints verificados por SHA-256 (conservando estados RNG de Python, NumPy, PyTorch y `DataLoader`).
   - `training_overfit_check` y `training_ablation` de un solo factor sobre particiones congeladas.

6. **Evaluación, diagnóstico y Optuna (`src/rfml_mcp/core/evaluation/`, `src/rfml_mcp/core/optimization/`)**:
   - Bloqueo por defecto de `split="test"` hasta autorización explícita (`final_test_authorized=True`).
   - Cálculo de `accuracy`, `balanced_accuracy`, precisión/recall/F1 macro y por clase, matriz de confusión, desglose por nivel de SNR con `n` por bin, baseline clásico `DSPFeatures+LogisticRegression`, latencia real `p50/p95`, paginación de errores, diagnóstico basado en evidencia y gráficas PNG.
   - Estudios Optuna respaldados en SQLite (`TPESampler` + `MedianPruner`) optimizando exclusivamente métricas de validación.

7. **Exportación ONNX y bundles reproducibles (`src/rfml_mcp/core/export/`)**:
   - Exportación ONNX con redirección `stdout -> stderr`, verificación de paridad PyTorch vs ONNX Runtime (`batch=1` y lote completo) y contrato `onnx_contract.json`.
   - Generación completa de carpetas autocontenidas con `config.yaml`, `model_config.json`, `model.py`, `train.py`, `inference.py`, `requirements.txt`, `experiment.ipynb`, `dataset_manifest.json`, `split_indices.npz`, `environment.json`, `model_summary.json`, `metrics.json`, `history.csv`, `preprocessing.json`, `labels.json`, `best_weights.pt`, `model.onnx`, `checkpoints/`, `plots/` y `manifest.json` SHA-256.

8. **Servidor MCP (66 herramientas) y CLI (`src/rfml_mcp/server.py`, `src/rfml_mcp/tools/`, `src/rfml_mcp/cli.py`)**:
   - Todas las herramientas de entorno, señales, GNU Radio, datasets, representaciones, modelos, entrenamiento, evaluación, optimización y exportación registradas en `FastMCP` sobre STDIO.

---

## 2. Archivos creados y modificados

- **Configuración y scripts raíz**: `pyproject.toml`, `requirements.local.lock.txt`, `install.sh`, `run_mcp.sh`, `test.sh`, `run_demo.sh`, `register_codex.sh`, `README.md`, `PROGRESS.md`, `IMPLEMENTATION_REPORT.md`, `docs/09_estado.md`.
- **Código fuente**:
  - `src/rfml_mcp/schemas/` (`__init__.py`, `common.py`, `signal.py`, `dataset.py`, `architecture.py`, `training.py`, `export.py`)
  - `src/rfml_mcp/storage/` (`__init__.py`, `workspace.py`, `database.py`, `artifacts.py`)
  - `src/rfml_mcp/core/` (`__init__.py`, `environment.py`, `signals/*`, `gnuradio/*`, `datasets/*`, `models/*`, `training/*`, `evaluation/*`, `optimization/*`, `export/*`; se eliminó el antiguo `src/rfml_mcp/core.py` tras migrar sus símbolos a `core/__init__.py`)
  - `src/rfml_mcp/tools/` (`__init__.py`, `_common.py`, `env_signals.py`, `data_models.py`, `train_eval_opt_export.py`)
  - `src/rfml_mcp/server.py`, `src/rfml_mcp/cli.py`
- **Ejemplos, GNU Radio, skills y tests**:
  - `gnuradio_examples/` (`generate_modulations_gr.py`, `modulations_demo.grc`, `README.md`)
  - `examples/` (`mcp_client.example.json`, `claude_code_mcp.example.json`, `codex_config.example.toml`, `demo_results_summary.json`)
  - `scripts/run_demo_experiment.py`
  - `.agents/skills/` (5 skills mejoradas + `rfml-gnuradio-integration/SKILL.md` + `rfml-scientific-comparison/SKILL.md`)
  - `tests/` (9 módulos nuevos + `test_core.py` preservado)

---

## 3. Pruebas ejecutadas y resultados

- **Linter (`ruff check src tests scripts`)**: 0 errores.
- **Suite `pytest -v` (25 pruebas en 10 módulos)**: **25/25 aprobadas** tras las últimas ediciones al código fuente, cubriendo:
  - Compatibilidad del núcleo seed (`test_core.py`)
  - Seguridad de rutas, symlinks, límites NPZ e integridad SHA-256 (`test_security_and_storage.py`)
  - Señales, tono complejo positivo para orden I/Q y endianness, SigMF/HDF5/CSV y pipeline DSP (`test_signals_and_dsp.py`)
  - Particionado estricto por sesión, rechazo de fugas e insuficiencia de sesiones (`test_datasets.py`)
  - Las 7 plantillas CNN, `ComplexConv1d`, YAML, parches inmutables y ejecución de `model.py` (`test_models.py`)
  - Overfit check, worker en subproceso, cancelación cooperativa, reanudación determinista en CPU y ablación (`test_training_and_worker.py`)
  - Evaluación, bloqueo del conjunto `test`, desglose por SNR, baseline DSP, latencia y Optuna (`test_evaluation_and_optimization.py`)
  - Paridad ONNX (`atol=1e-5`, `rtol=1e-4`), ejecución autónoma de `model.py`, `inference.py` (PyTorch y ONNX), `train.py` y celdas de `experiment.ipynb` (`test_export_and_onnx.py`)
  - Cliente real MCP STDIO (`initialize`, `tools/list`, `tools/call` y sobres de error) (`test_mcp_stdio.py`)
  - Flujo E2E IQ vs STFT con adaptador de capturas compartidas (`test_e2e.py`)

---

## 4. Resultados reales medidos en el experimento de demostración (`./run_demo.sh`)

- **Fuente de datos**: `synthetic_reference_rf` (4 clases: `BPSK`, `QPSK`, `QAM16`, `QAM64`; 16 niveles de SNR de `-10` a `+20` dB paso `2` dB; 4 sesiones independientes por clase/SNR; ventanas `[2, 128]`; particiones congeladas por sesión `train=2048`, `validation=1024`, `test=1024`, `split_hash=9b278074fd25c4bf...`).
- **Comparaciones en validación (8 épocas, `AdamW lr=0.002`, `batch_size=128`, `seed=42`)**:
  - `E01_baseline_compact` (`CompactCNN1D`, 11,044 params): `val_acc=0.3008`, `val_macro_f1=0.2720`
  - `E02_wider_filters` (`[48, 96]`, 24,244 params): `val_acc=0.2920`, `val_macro_f1=0.2628`
  - `E03_kernel_k3` (`kernel_size=3`, 6,692 params): `val_acc=0.3037`, `val_macro_f1=0.2628`
  - `E04_deeper_3blocks` (`CustomCNN1D`, 52,260 params): `val_acc=0.4502`, `val_macro_f1=0.4122`
  - `E05_dropout_bn` (`CompactCNN1D + BatchNorm1d + Dropout(0.25)`, 11,236 params): `val_acc=0.5215`, `val_macro_f1=0.5307`
  - `E06_spectrogram_2d` (`SpectrogramCNN2D` sobre STFT `[1, 64, 5]`, 10,996 params): `val_acc=0.2930`, `val_macro_f1=0.2550`
  - `E07_optuna` (`study_d1004e9dc6f2`, 6 trials sobre validación): mejor `trial #2` con `val_macro_f1=0.2832` (6 épocas, sin BatchNorm en `CustomCNN1D`)
- **Evaluación final autorizada sobre `test` (`E05_dropout_bn`)**:
  - `accuracy=0.5381`, `macro_f1=0.5479` (vs baseline DSP `DSPFeatures+LogisticRegression`: `accuracy=0.5098`, `macro_f1=0.5030`)
  - F1 por clase: `BPSK=0.7261`, `QPSK=0.6430`, `QAM64=0.4622`, `QAM16=0.3605`
  - Progresión por SNR (`n=64` por bin): desde `0.3438` (`-10 dB`) y `0.2813` (`-2 dB`) hasta `0.7656` (`+8 dB`) y `0.7188` (`+12/+18 dB`)
- **Paridad ONNX y latencia CPU (`batch=1`)**:
  - `model.onnx` (opset 18, `55,689` bytes): `max_abs_diff=1.788e-07`, `batch1_max_abs_diff=5.960e-08` (aprobado)
  - Latencia CPU (`4` threads, 100 repeticiones): `mean=0.209 ms`, `p50=0.202 ms`, `p95=0.234 ms` (`4,785.3` muestras/s)
- **Tiempo total de `./run_demo.sh`**: `146.31 s`.

---

## 5. Dependencias verificadas y problemas resueltos

- **Entorno verificado**: `.venv/bin/python` (Python 3.14.4), `pip check` sin conflictos; lock local guardado en `requirements.local.lock.txt`.
- **Problemas encontrados y corregidos durante la verificación**:
  1. `Database._init_schema()` ejecutaba `executescript()` dentro de `transaction()`, causando `OperationalError: cannot commit - no transaction is active` al hacer `executescript` commit implícito. Corregido separando la inicialización del esquema.
  2. `load_verified_weights()` ordenaba por `created_at DESC` con resolución de 1 segundo, devolviendo el hash de la época anterior cuando dos épocas terminaban dentro del mismo segundo. Corregido ordenando por `rowid DESC`.
  3. `models.config_json` almacenaba claves auto-inferidas (`in_channels`), lo que impedía propagar cambios de `out_channels` en `model_modify`. Corregido guardando `editable_config` para parches y materializando `normalized_config` en `codegen`/`export`.
  4. `RFMLModel` generaba claves `net.0.*` incompatibles con `best_weights.pt` (`0.*`). Corregido heredando `RFMLModel(nn.Sequential)`.

---

## 6. Limitaciones pendientes e instrucciones finales

- **Limitaciones**:
  - GNU Radio no está instalado en este equipo (`ModuleNotFoundError: No module named 'gnuradio'`), por lo que la integración en vivo con GNU Radio y un servidor MCP externo de GNU Radio queda preparada por contrato y scripts (`gnuradio_examples/`), pero no validada contra el binario real de GNU Radio en este host.
  - No existe GPU CUDA en este host; el entrenamiento y la exportación se validaron íntegramente en CPU.
  - La capacidad streaming V3 (`ZeroMQ`) no está implementada en V1/V2.
- **Uso**:
  - Verificar todo: `./test.sh`
  - Ejecutar demostración completa: `./run_demo.sh`
  - Iniciar servidor MCP STDIO: `./run_mcp.sh`
  - Registrar en Codex: `./register_codex.sh`
