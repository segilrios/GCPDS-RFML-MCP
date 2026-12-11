# Ejemplos de integración con GNU Radio

GNU Radio vive separado del entorno `.venv` de PyTorch/RFML (normalmente instalado mediante `apt install gnuradio` usando `/usr/bin/python3`).

## Flujo de intercambio por archivos (workspace compartido)
1. Ejecutar GNU Radio (script Python o `.grc`) escribiendo pares `.sigmf-data` + `.sigmf-meta` (formato `cf32_le`) o archivos binarios acompañados de `.manifest.json` dentro de `workspace/captures/`.
2. Desde el servidor MCP RFML o CLI, descubrir e importar las capturas:
   - `signal_import` por archivo individual, o
   - el adaptador `discover_shared_captures` / `import_gnuradio_bundle`.

## Archivos incluidos
- `generate_modulations_gr.py`: genera múltiples sesiones independientes de `BPSK`, `QPSK`, `QAM16` y `QAM64` con ruido gaussiano y conformación RRC en formato SigMF.
- `modulations_demo.grc`: flowgraph headless equivalente para GNU Radio Companion (`no_gui`).

> Nota: Si GNU Radio no está instalado en la máquina actual, el proyecto provee un generador de referencia independiente en `rfml_mcp.core.signals.synthetic` etiquetado explícitamente como `source="synthetic_reference_rf"` para evitar afirmar una validación en vivo no ejecutada.
