---
name: rfml-training-diagnosis
description: Diagnosticar fallos de convergencia, sobreajuste, NaN o bloqueos durante el entrenamiento PyTorch en RFML.
---
# Diagnóstico de Entrenamiento Basado en Evidencia

1. **Verifica salud antes de escalar**: antes de lanzar entrenamientos largos, ejecuta `training_overfit_check(experiment_config_id, steps=30)` para confirmar descenso real de pérdida y gradientes finitos sobre un batch.
2. **Supervisión no bloqueante**: usa `training_run` (worker independiente) y consulta `training_status`, `training_report` y `evaluation_diagnose`. Si debes detener, usa `training_stop` y reanuda de forma determinista con `training_resume`.
3. **Patrones diagnósticos**:
   - **Train alto / Val bajo**: sobreajuste o cambio de dominio entre sesiones; incorpora `Dropout`, `BatchNorm1d`, `weight_decay` o augmentations físicas en `train` (`augmentation_configure`).
   - **Train bajo / Val bajo**: baja capacidad, `lr` inadecuado o SNR muy bajo; revisa `evaluation_snr` y `evaluation_errors`.
   - **Val sospechosamente mayor que Train**: ejecuta `dataset_validate` para descartar anomalías de particionado o exceso de regularización en train.
   - **NaN / divergencia**: verifica finitud con `signal_validate`, reduce `lr` y confirma `gradient_clip_norm`.
4. **No diagnostiques solo con accuracy global**: inspecciona siempre `evaluation_confusion_matrix` y `evaluation_snr` con su tamaño de muestra `n` por bin.
