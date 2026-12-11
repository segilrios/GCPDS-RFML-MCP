# Plan de implementación incremental

| Fase | Tareas concretas | Gate de aceptación |
|---|---|---|
| 0 Entorno | .venv, dependencias, inventario CPU/GPU, pytest, Inspector, fijar lock comprobado, leer repo | CLI y tools/list reales; sin dependencias globales Python |
| 1 Contratos | Pydantic schemas, envelope errores, storage IDs/SQLite y hash, workspace, import NPZ/SigMF/raw, fixtures | roundtrip datos y metadata, errores de formato y traversal |
| 2 Datos | group split, ventanas, normalization, class map, balance, stats, PSD/constelación, DataLoader | [N,2,L], no leakage, índices congelados, SNR verificable |
| 3 CNN | migrar core.py, registry tipado, shape inference, limit de activación/costo, ID capas, templates, immutable patches, summary | compact CNN 11044 params (4 clases), variantes y rechazos dimensionales |
| 4 Training | engine, train/eval, optimizer scheduler, early stop, worker subprocess, SQLite queue, watchdog, checkpoints, resume | overfit batch, progreso, cancel, resume determinista en CPU; logs sin bloquear MCP |
| 5 Eval | classification metrics, SNR bins, comparison, baseline DSP, gráficas, costo, test lock | dos runs con mismos splits, reporte con denominadores, test reservado |
| 6 Artefactos | Jinja2/nbformat, exportar code + config + deps + split + labels + preprocess; notebook con explicaciones | reproducir fuera de MCP con mismos datos y semilla |
| 7 GNU Radio | inspeccionar tools/list del servidor real; file sink + manifest; importar, entrenar, evaluar | E2E medido con archivos reales de GNU Radio; sin afirmar integración si falta servidor |
| 8 ONNX | export eval, fixture, ONNX Runtime CPU, parity atol/rtol, benchmark RPi opcional | logits pareados y contrato entrada reproducible |
| 9 V2 | STFT/CNN2D, ResNet, Optuna y TorchSig adapters con versiones fijas | matched splits, búsquedas acotadas y selección sobre validation |
| 10 V3 | ZMQ/replay, buffering, inferencia, chunks, discontinuities, Pi | equivalencia replay; drops y latencia medidos |

Orden recomendado: F0–F8 para V1; F9–F10 posteriores. En F4 usar subprocess propio con protocolo JSON/SQLite y logs, no Celery/Redis al inicio. No usar MLflow hasta requerir tracking externo. En F6 el código generado debe usar la misma configuración, no un segundo constructor divergente.

## Iteraciones del caso de demostración
E01 CompactCNN; E02 kernel; E03 filtros; E04 profundidad; E05 dropout; E06 BN; E07 longitud (misma unidad de origen y particiones); E08 IQ vs STFT (V2); E09 Optuna (V2); E10 ONNX. Una variable por ablation, semillas y presupuesto declarados. Para comparación de longitud y representación garantizar mismo origen y no equivaler arbitrariamente distintas ventanas; reportar cobertura y coste. Comparar contra features DSP (estadísticas amplitud, fase diferencial, PSD) y clasificador simple con idénticos splits.

## Búsqueda Optuna V2
Objetivo val_macro_f1; 20 trials como ejemplo, presupuesto total de estudio separado del presupuesto individual. Espacio: lr log 1e-5..1e-2; blocks 2..5; filters [16,32,64,128]; kernels [3,5,7,11]; dropout 0..0.5; batch [32,64,128,256]. Validar arquitectura y presupuesto antes de entrenar cada trial; registrar pruned, failed, completed; seed sampler; persistir study. No acceder al test. Selección multiobjetivo opcional F1/params/latencia medida; no confundir métrica de validación con generalización final.

## Gestión de entrega
Crear rama desde develop solo tras revisar reglas y divergencia; commits pequeños por fase; PR a develop. Documentar resultados y dependencias. Entregar README con demo reproducible y límites explícitos. Los checkpoints, capturas y datasets grandes no se suben a Git. Si falta un componente, dejar estado real y criterio pendiente; no marcar una fase aprobada por solo generar archivos.
