# Pruebas y criterios de aceptación

## Unitarias
- IQ: endianness/order conocido mediante señal compleja de frecuencia positiva, conversión ci8/ci16/cf32, longitud y metadata, NaN, truncado, etiquetas; NPZ sin pickle y cuotas.
- Ventanas: índices esperados para L/hop/tail, anotaciones, normalización conjunta P≈1 excepto silencio, potencia conservada; splits disjuntos por sesión y hash; test leakage inyectado; balance solo train.
- CNN: baseline 2->32 k7 (480), 32->64 k5 (10304), Linear 64->4 (260) = 11044; forward [3,2,128]->[3,4]; grupos inválidos, kernel/padding/stride extremos, salida incorrecta, layer no permitida, presupuesto, activación excesiva, patch inmutable. Validar tamaños antes de asignación.
- Config: errores de optimizador/loss, device no disponible, batch/epochs fuera de límite, scheduler incompatible, path traversal/symlink y archivos corruptos.

## Integración
- MCP initialize/tools/list/tools/call por STDIO; schemas y tipos; salida limpia; cliente Inspector. Al menos probar environment, model_validate y signal_inspect. Probar errores y reinicio.
- Worker: start inmediato y status; métricas monotónicas por epoch, validación sin actualización, stop, watchdog, failure, reanudación y checkpoint atómico, idempotencia, locks y recovery de jobs huérfanos. Comparar entrenamiento continuo vs pausa/reanudación al mismo epoch con CPU y condiciones fijas, incluyendo RNG del sampler; declarar tolerancias. No deserializar checkpoints externos.
- Overfit single batch real o synthetic etiquetado con estructura; pérdida decreciente y gradientes finitos. Dataset de ruido y etiqueta aleatoria solo prueba de infraestructura, no éxito científico.
- Evaluación: accuracy, balanced accuracy, macro F1, precision/recall, matriz por clase, curva SNR con n por bin (desconocido separado); baseline simple; test bloqueado hasta selección. Reportar incertidumbre cuando sea viable, no objetivos de accuracy arbitrarios.
- Export: misma representación/normalización; ONNX logits comparados con PyTorch eval, por ejemplo atol 1e-5 y rtol 1e-4 FP32 CPU, ajustar con justificación; dynamic batch si requerido; latencia p50/p95 batch=1, warmup, repeticiones, hardware/threads; memoria y tamaño.
- Notebook: ejecutar desde entorno limpio, con dataset y lock documentados, resultados dentro de tolerancia.

## E2E
GNU Radio genera múltiples sesiones independientes por modulación/SNR; sidecar -> signal_import -> dataset_create/split/validate -> model_create -> training_run/status -> evaluation -> export. Inspección de clase/SNR y split congelado. Ejecutar smoke pequeño y después demostración completa. Guardar evidencias `pytest`, logs, reports y manifest. Si GNU Radio real no está disponible usar fixture marcado synthetic y registrar gate pendiente.
