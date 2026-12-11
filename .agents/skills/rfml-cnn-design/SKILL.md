---
name: rfml-cnn-design
description: Construir, validar y modificar CNN declarativas válidas para señales IQ (1D) y espectrogramas STFT (2D).
---
# Diseño Declarativo de CNN para RFML

1. **Inspecciona el contrato del dataset primero**: ejecuta `dataset_summary` para confirmar `input_shape` (`[2, L]` para IQ o `[1, F, T]` para STFT) y `num_classes`.
2. **Usa solo el registro permitido**: consulta `model_list_layers` y `model_list_templates`. Usa `CompactCNN1D` (11,044 parámetros en `[2, 128] -> 4` clases) como baseline antes de escalar profundidad o filtros.
3. **Valida antes de crear o entrenar**:
   - Ejecuta `model_validate` para verificar inferencia de `in_channels`/`num_features`/`in_features`, divisibilidad de `groups`, presupuesto de parámetros (perfil del curso: `<= 250000`), límite de activaciones, campo receptivo y ausencia de `Softmax`/`LogSoftmax` previo a `CrossEntropyLoss`.
   - Usa `model_estimate_cost` para revisar MACs y memoria estimada para tu `batch_size`.
4. **Ediciones inmutables**: modifica arquitecturas únicamente mediante `model_modify`, `model_add_layer` o `model_remove_layer` usando los `id` de capa; esto genera un nuevo `model_id` sin alterar runs previos.
5. **Extensiones**: las convoluciones separables (`SeparableConv1d`), bloques residuales (`ResidualBlock1d/2d`), convoluciones dilatadas y `ComplexConv1d` (extensión experimental de canales I/Q emparejados) están disponibles en el mismo constructor declarativo sin usar `eval`/`exec`.
