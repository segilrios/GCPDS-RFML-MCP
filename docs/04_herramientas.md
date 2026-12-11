# Contrato de herramientas MCP (objetivo)

Nombres snake_case para compatibilidad con clientes; mapear los nombres conceptuales `training.configure` del curso a `training_configure`. Los únicos disponibles en el seed son environment_validate, model_list_layers, model_validate y signal_inspect (NPZ). Las demás son especificaciones a implementar, no herramientas existentes.

Contrato normalizado futuro: `{ok:true,schema_version:"1.0",data:{...},warnings:[],artifact_refs:[]}`; error `{ok:false,error:{code,message,field,retryable},warnings:[]}` o error nativo MCP con información equivalente. Identificadores opacos; no arrays grandes. `status` y `list` paginados; mutaciones idempotentes cuando corresponda. Validación no inicia entrenamientos. Todas las operaciones de configuración generan versión nueva.

| Herramienta | Entradas principales | Salida/criterio |
|---|---|---|
| environment_validate | ninguna | versiones, CPU/GPU, workspace |
| environment_resources | ninguna | memoria libre, disco, GPU |
| environment_benchmark | device, repetitions | tiempo, shape, condiciones |
| environment_determinism | seed, device | comparación de dos ejecuciones |
| signal_import | relative_path, manifest | capture_id, hash y metadata |
| signal_list | filters, cursor, limit | IDs y resumen |
| signal_inspect | relative_path (seed); capture_id futuro | shape/dtype/potencia/metadata |
| signal_validate | capture_id | errores, warnings |
| signal_statistics | capture_id, sample_range | potencia, DC, clipping |
| signal_plot | capture_id, plot_type, limit | artifact IDs |
| dataset_create | capture_ids, window_length, hop, split, representation, normalization, seed | dataset_id, clase y grupos |
| dataset_window | dataset_id, length, hop, tail_policy | nueva revisión |
| dataset_split | dataset_id, fractions, strategy, seed | split hash y grupos |
| dataset_normalize | dataset_id, method, eps | nueva revisión |
| dataset_balance | dataset_id, method | nueva revisión |
| dataset_summary | dataset_id | tamaños, clase/SNR, forma |
| dataset_validate | dataset_id | integridad y leakage |
| dataset_export | dataset_id, format | manifest/artifact |
| model_list_layers | ninguna | argumentos/defaults/límites |
| model_list_templates | task, representation | templates |
| model_create | config, profile | model_id y summary |
| model_modify | model_id, typed_patch | nuevo model_id |
| model_add_layer | model_id, position, layer | nueva revisión |
| model_remove_layer | model_id, layer_id | nueva revisión |
| model_validate | config (seed) o model_id futuro | shapes, parámetros, problemas |
| model_summary | model_id | arquitectura y formas |
| model_estimate_cost | model_id, batch_size | params/MACs/memoria aprox |
| model_generate_code | model_id | model.py |
| training_configure | dataset_id, model_id, training_config | experiment_config_id |
| training_run | experiment_config_id, idempotency_key | run_id, QUEUED |
| training_status | run_id | estado, epoch, métricas, ETA estimada si medible |
| training_stop | run_id | CANCEL_REQUESTED |
| training_resume | run_id, checkpoint_id, allowed_overrides | nuevo run_id |
| training_overfit_check | experiment_config_id, steps | pérdidas y finitud gradiente |
| training_ablation | experiment_config_id, factors, values, budget | IDs de runs comparables |
| training_report | run_id | artefactos y resumen |
| evaluation_run | run_id, split=validation, final_test_authorized=false | metric ID |
| evaluation_confusion_matrix | evaluation_id | matriz, labels, gráfico |
| evaluation_snr | evaluation_id | métricas y n por SNR |
| evaluation_compare | run_ids, split | tabla con checks equivalencia |
| evaluation_latency | run_id, device, batch, warmup, repetitions | p50/p95 y entorno |
| evaluation_errors | evaluation_id, page | errores, IDs de ejemplos |
| evaluation_diagnose | run_id | reglas diagnósticas y evidencia |
| model_export | run_id, format, options | artefactos |
| model_export_onnx | run_id, opset, dynamic_batch | modelo, contrato, parity |
| model_verify_parity | run_id, device, atol, rtol | errores máximos, pass |
| augmentation_configure | dataset_id, transforms | revisión/config |
| augmentation_verify | dataset_id, transform | controles de invariantes |
| pipeline_validate | dataset_id | validación semántica |
| pipeline_benchmark | dataset_id, configs | throughput, memoria |
| representation_configure | dataset_id, representation | revisión |
| representation_compare | run_ids | comparación pareada |
| stft_configure | dataset_id, fft, hop, window, center, scale | revisión |
| optimization_create | experiment_config_id, search_space, trial_budget, objective | study_id |
| optimization_run/status/stop/best/report | study_id | estado, resultados, mejor config |
| streaming_status/replay_compare | stream_id, chunk_sizes | V3: estado, equivalencia |

## Hiperparámetros del motor de entrenamiento
Config tipada con `epochs`, `batch_size`, `seed`, `device`, `precision`, `num_workers`, `shuffle`, `prefetch_factor`, `optimizer` (Adam/AdamW/SGD/RMSprop, lr, wd, momentum/betas/eps según tipo), `scheduler` (none/StepLR/CosineAnnealing/ReduceLROnPlateau con frecuencia y monitor), `loss` (CrossEntropy, weights, label_smoothing; BCE/MSE/L1 solo tareas futuras), `gradient_clip_norm`, early stopping (patience,min_delta,monitor,mode), checkpoint_every, budgets. Validar compatibilidad tarea/pérdida/shape/labels; `auto` usa CUDA si disponible y apto, caso contrario CPU. Solicitud explícita CUDA sin dispositivo: error claro. FP32 por defecto; AMP según soporte, guardar scaler. `num_workers=0` inicial; nunca usar prefetch_factor con 0 workers. Guardar RNG Python, NumPy, CPU/CUDA, generador/sampler de DataLoader y scheduler. Determinismo con flags previos a inicialización CUDA; no prometer igualdad entre hardware distinto.
