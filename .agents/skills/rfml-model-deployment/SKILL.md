---
name: rfml-model-deployment
description: Exportar modelos entrenados a ONNX, verificar paridad numérica, medir latencia y generar bundles reproducibles.
---
# Exportación, Paridad ONNX y Despliegue

1. **Selecciona un run completado y verificado**: consulta `training_report` para confirmar el `run_id`, el checkpoint ganador y `best_weights.pt` verificado por SHA-256.
2. **Exportación ONNX y paridad**:
   - Ejecuta `model_export_onnx(run_id, opset=18, dynamic_batch=True)` para generar `model.onnx` y `onnx_contract.json`.
   - Comprueba equivalencia numérica con `model_verify_parity` (`atol=1e-5`, `rtol=1e-4`) tanto para lote múltiple como para `batch=1`.
3. **Medición real de latencia**: ejecuta `evaluation_latency(run_id, batch_size=1)` para medir `p50_ms` y `p95_ms` en el hardware real; nunca estimes FPS a partir de MACs teóricos.
4. **Exportación reproducible autocontenida**: ejecuta `experiment_export(run_id)` para generar una carpeta autónoma con `config.yaml`, `model_config.json`, `model.py`, `train.py`, `inference.py`, `experiment.ipynb`, `labels.json`, `preprocessing.json`, `best_weights.pt`, `model.onnx` y `manifest.json` SHA-256.
5. **Verificación fuera del MCP**: ejecuta `python model.py` y `python inference.py --backend onnx` dentro de la carpeta exportada antes de entregar.
