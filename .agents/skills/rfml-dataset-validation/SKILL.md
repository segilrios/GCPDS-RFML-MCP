---
name: rfml-dataset-validation
description: Validar integridad física, metadatos, particionado por sesión sin fugas y preprocesamiento de datasets RF.
---
# Validación de Datasets e Integridad Física RF

1. **Inspección y registro de capturas**: importa archivos con `signal_import` (SigMF preferido, NPZ sin pickle, NPY/raw/CSV con manifiesto explícito, HDF5) y verifica con `signal_validate`, `signal_statistics` y `signal_plot`.
2. **Nunca inventes metadatos físicos**: si `snr_db` no consta en metadatos o simulación controlada, consérvalo como desconocido (`null`/`NaN` y `snr_source="unknown"`). No infieras orden I/Q ni `sample_rate_hz` por la forma del arreglo.
3. **División por sesión antes de ventanear**: al llamar `dataset_create`, garantiza al menos 3 sesiones independientes por clase. Las sesiones se congelan en `train`/`validation`/`test` antes de segmentar ventanas y calcular hashes de contenido.
4. **Normalización y balanceo sin fugas**:
   - Usa normalización conjunta por potencia (`joint_power`) conservando `original_power`, o `standard_train` ajustada solo en `train`.
   - El balanceo (`dataset_balance`) y las augmentations físicas (`augmentation_configure`: rotación de fase, CFO, ganancia, AWGN, desequilibrio IQ, multitrayectoria) aplican exclusivamente a `train`.
5. **Gate obligatorio antes de entrenar**: ejecuta `dataset_validate` y `pipeline_validate` y confirma `valid: true`, `session_disjoint: true` y `content_disjoint: true`.
