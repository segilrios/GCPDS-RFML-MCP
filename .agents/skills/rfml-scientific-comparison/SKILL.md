---
name: rfml-scientific-comparison
description: Comparar arquitecturas, representaciones IQ vs STFT y ablaciones con rigor estadístico y trazabilidad.
---
# Comparación Científica en RFML

1. **Equivalencia de particiones**: usa `evaluation_compare` o `representation_compare` y confirma `identical_split_hash: true` cuando las arquitecturas usen el mismo dataset base.
2. **Comparación de representaciones (IQ vs STFT)**: deriva la revisión STFT directamente desde el dataset IQ con `stft_configure` para garantizar exactamente las mismas sesiones en train, validation y test.
3. **Reporte multiperspectiva**: compara siempre `macro_f1`, `balanced_accuracy`, `accuracy`, número de parámetros, `macs_per_sample`, tiempo de entrenamiento y rendimiento por nivel de SNR (`evaluation_snr`), además del baseline DSP clásico.
4. **Honestidad científica**: no interpoles métricas faltantes, no ocultes clases débiles ni reportes exactitud sobre ruido/etiquetas aleatorias como éxito de clasificación.
