# Contexto y alcance

El curso GCPDS-Syntropy (Universidad Nacional de Colombia) concibe el harness como middleware entre operador humano, agente LLM y herramientas de adquisición, entrenamiento e inferencia. Documentos del repositorio: `milestone/final-milestone-alignment.md`, `milestone/M2_class.md`, `notebooks/m1_1_minimal_training_harness.ipynb`, `notebooks/m2_exploration.ipynb`. El primer notebook contiene una CompactCNN y datos gaussianos con etiquetas aleatorias únicamente para explicar entrenamiento; no constituyen benchmark de clasificación.

## Objetivo
Crear una plataforma de experimentación para redes convolucionales sobre señales SDR. No construir una única red fija. El usuario define las características de adquisición, tarea, representación, arquitectura, entrenamiento y presupuesto; el agente coordina dos MCP; el motor valida, ejecuta y registra. El aporte diferencial es el constructor declarativo CNN, contrato RF y generación reproducible de artefactos.

## Alcance por versión
| Capacidad | V1 | V2 | V3 |
|---|---|---|---|
| MCP STDIO, CLI, IQ/NPZ/SigMF/raw | sí | sí | sí |
| CNN1D dinámica, configuración y checkpoints | sí | sí | sí |
| Métricas por clase/SNR, comparación, gráficas | sí | sí | sí |
| Python/notebook reproducible y ONNX | sí | sí | sí |
| STFT/CNN2D, residuales, TorchSig, Optuna | no | sí | sí |
| Streaming, ZMQ, inferencia GNU Radio/RPi | no | no | sí |
| CNN compleja, denoising, regresión | no | no | opcional |

V1 es clasificación multiclase cerrada con logits [B,K]. No ofrecer detección de señales múltiples, segmentación ni estimación de parámetros como si fueran la misma tarea. Usar módulos separados en extensiones. El curso recomienda perfil de 250k parámetros, 7200 s, batch 256, épocas 20; baseline IQ [N,2,128]. El modelo debe aceptar otras longitudes válidas. No imponer estas cotas como límite científico universal.

## Roles
- GNU Radio MCP: configura flowgraphs, simula/captura IQ, almacena señales y metadatos. No se presupone su API exacta.
- RFML MCP: importa/inspecciona, prepara datos, construye modelos, entrena, evalúa y exporta.
- Agente: descubre herramientas, traduce lenguaje natural a configuración, propone y supervisa experimentos. No lleva señales masivas en contexto.
- Usuario: autoriza presupuesto, tarea, alcance y selección final.

## Caso demostrador
BPSK, QPSK, 16QAM, 64QAM; -10 a 20 dB paso 2 (16 niveles); objetivo 1000 ventanas por clase/SNR (64k ventanas). Ventana 128, 8 muestras/símbolo como punto de partida, pulsos RRC con rolloff declarado, ganancia, fase, offset y canal documentados. Varias realizaciones independientes en cada grupo clase/SNR; dividir por sesión 70/15/15 aproximado y estratificado cuando sea posible. Adam, lr .001, batch 128, 20 épocas, F1 macro. No inventar cifras; medir y reportar por SNR. Baseline 11044 parámetros. Usar caso más pequeño como smoke test.
