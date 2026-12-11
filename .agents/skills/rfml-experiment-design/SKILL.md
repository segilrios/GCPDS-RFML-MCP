---
name: rfml-experiment-design
description: Diseñar ablaciones controladas, optimización Optuna acotada y evaluación científica sobre particiones congeladas.
---
# Diseño Experimental en RFML

1. **Establece pregunta, presupuesto y línea base**: verifica recursos con `environment_validate` y `environment_resources`. Usa el perfil `course` (`max_parameters=250000`, `max_epochs=20`, `max_batch_size=256`, `max_runtime_seconds=7200`) salvo autorización explícita para `experimental`.
2. **Particiones congeladas**: todas las comparaciones (`evaluation_compare`, `representation_compare`, `training_ablation`) deben compartir el mismo `split_hash` (o derivar del mismo conjunto de sesiones congeladas).
3. **Cambia una variable por experimento**:
   - Baseline `CompactCNN1D` -> variar filtros -> variar kernel -> añadir profundidad -> añadir Dropout/BatchNorm -> comparar IQ vs STFT (`stft_configure` + `SpectrogramCNN2D`).
   - Compara también contra el baseline clásico de características DSP incluido automáticamente en `evaluation_run`.
4. **Optimización acotada**: usa `optimization_create` y `optimization_run` optimizando únicamente métricas de `validation` (`val_macro_f1` o `val_loss`) dentro de un presupuesto explícito de `n_trials` y tiempo.
5. **Bloqueo del conjunto de prueba**: nunca evalúes `split="test"` durante la exploración. Solicita autorización explícita para llamar `evaluation_run(..., split="test", final_test_authorized=True)` únicamente sobre el modelo final seleccionado.
