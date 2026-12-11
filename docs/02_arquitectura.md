# Arquitectura y diseño de componentes

```mermaid
flowchart TD
 U[Operador] --> A[Agente MCP]
 A --> G[MCP GNU Radio]
 A --> R[MCP RFML]
 G --> W[Workspace compartido: IQ + metadatos]
 W --> D[Importación y dataset]
 R --> D
 R --> B[Constructor CNN]
 D --> T[Worker PyTorch]
 B --> T
 R --> Q[Registro SQLite / cola]
 Q --> T
 T --> E[Evaluación y exportación]
 E --> W
```

## Organización objetivo
```
src/rfml_mcp/
  server.py, cli.py
  schemas/{signal,dataset,architecture,training,optimization}.py
  tools/{environment,signals,datasets,models,training,evaluation,optimization,export}.py
  core/
    signals/{loaders,transforms,validation}.py
    datasets/{windowing,splitting,dataloader}.py
    models/{builder,registry,shape_inference,validation,profiler}.py
    training/{engine,checkpoints,callbacks,worker}.py
    evaluation/, optimization/, export/
  storage/{artifacts,database,experiments}.py
configs/, templates/, examples/, tests/, docs/, workspace/
```
El seed tiene `core.py`; migrar a paquete `core/` conservando imports/compatibilidad y tests. No crear decenas de archivos vacíos como sustituto de funciones. Las interfaces MCP deben ser delgadas.

## Motor de modelos
Registry de `Conv1d/2d`, BatchNorm, GroupNorm, LayerNorm, activaciones ReLU/LeakyReLU/GELU/SiLU/Tanh, pooling, dropout, Flatten, Linear. V1: Conv1D secuencial; V2: bloques residuales (proyección cuando cambian dimensiones), dilatadas, separables, CNN2D. Futuro: complejas. `in_channels`, `num_features`, `in_features` inferidos cuando no se indican; si se indican deben coincidir. Validar argumentos específicos, rangos y tipos sin coerción peligrosa, divisibilidad de groups, límites de activación y costo acumulado, forma de salida [B,K], ausencia de softmax previo a CrossEntropy. Para Conv1D numérica simétrica: Lout=floor((Lin+2p-d(k-1)-1)/s+1); params=Cout*(Cin/groups*k+bias). Formas de pooling y padding same/valid según PyTorch. Preflight de metatensor, cálculo de MACs/activaciones y forward de prueba. Evaluar memoria del entrenamiento con batch antes de asignar tensores grandes. Inicialización configurable (default PyTorch, Kaiming, Xavier); pesos externos no confiables prohibidos.

Plantillas V1 compact y custom; V2 RadioML CNN, ResNet1D, spectrogram CNN2D y depthwise. Representarlas con configuración en lo posible. Las modificaciones se realizan mediante patch tipado sobre layer IDs estables y crean una revisión; no editar un modelo ya vinculado a un run. Reportar forma, parámetros, MACs aproximados, campo receptivo, tamaño de pesos y activaciones. No confundir MACs con tiempo real.

## Ejecutor persistente
SQLite con tablas `captures`, `datasets`, `models`, `experiments`, `metrics`, `artifacts`, `jobs`; IDs opacos, config_hash y created_at; claves foráneas. Dataset/arquitectura inmutables. SQLite WAL, transacciones cortas y unique idempotency_key por lanzamiento. Estados QUEUED -> RUNNING -> COMPLETED/FAILED/CANCELLED/TIMED_OUT; CANCEL_REQUESTED mientras se cierra de forma segura. Worker separado, una tarea concurrente inicialmente. PID/heartbeat, watchdog tiempo/memoria, recuperar estado tras caída; no usar un PID antiguo sin verificar identidad. No bloquear llamada MCP. Stop por señal cooperativa, guardar checkpoint solo consistente; watchdog fuerza cierre si no responde. Reanudación a partir de epoch boundary, con nuevo run que referencia padre y checkpoint. Verificar compatibilidad de dataset/modelo/config, permitir únicamente cambios declarados. No prometer equivalencia bit a bit entre GPUs/versiones.

## Artefactos por run
config.json, model_config.json, dataset_manifest.json, split_indices.npz, environment.json, model_summary.json, history.csv, metrics.json, labels.json, preprocessing.json, checkpoint latest/best, weights.pt, model.onnx, plots (learning_curves, confusion_matrix, accuracy_vs_snr), model.py, train.py, inference.py, experiment.ipynb, requirements.lock, README de reproducción. Manifest con SHA256, esquema, ruta relativa y tipo. Escritura temporal + rename en mismo filesystem. Los notebooks exportados deben ejecutar sin MCP ni LLM y respetar el contrato de datos.

## Seguridad y límites
Workspace absoluto autorizado; resolver symlinks, bloquear traversal y archivos fuera del root; cuotas por archivo/NPZ descomprimido, dataset, activaciones, RAM, almacenamiento, tiempo y concurrencia. Usar allow_pickle=False. Checkpoints PyTorch completos únicamente creados por el servidor y verificados; pesos externos en formatos seguros. No ejecutar código del LLM. STDIO local, logs stderr, sin listener público. Si se añade HTTP, auth, TLS, allowlist de origen y cuotas. No enviar datos masivos al LLM; solo resúmenes/rutas/IDs. No borrar artefactos sin aprobación.
