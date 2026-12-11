# Estado verificado del proyecto

## Resumen ejecutivo
- **Estado general:** V1 + extensiones V2 principales (STFT/CNN2D, residuales, convoluciones separables y dilatadas, Optuna) implementadas, integradas y verificadas en `.venv` (Python 3.14.4).
- **Servidor MCP STDIO:** 66 herramientas tipadas registradas en `rfml_mcp.server` con sobre estructurado `ToolResponse`/`ToolErrorResponse`, verificadas mediante cliente MCP real (`mcp.ClientSession` + `stdio_client`).
- **Pruebas automatizadas:** `./test.sh` ejecuta `ruff check src tests scripts` (0 errores) y `pytest -v` (25 pruebas unitarias, integración, seguridad, DSP, particionado anti-fuga, worker en subproceso, reanudación determinista, evaluación, Optuna, ONNX/ORT, ejecución autónoma de código y notebook, protocolo STDIO MCP y E2E).
- **Experimento de demostración:** `./run_demo.sh` ejecutó el flujo completo sobre `BPSK`, `QPSK`, `QAM16` y `QAM64` en 16 niveles de SNR (`-10` a `+20` dB paso `2` dB) utilizando el generador de referencia `synthetic_reference_rf` (debido a ausencia de GNU Radio en el host), comparando 6 configuraciones + estudio Optuna acotado + evaluación test autorizada + paridad ONNX (`max_abs_diff = 1.79e-07`) y exportación de bundle ejecutable. Ver métricas reales en `examples/demo_results_summary.json`.

## Limitaciones verificadas y honestas
- **Dependencias opcionales verificadas en `.venv`:** `pyzmq==27.3.0`, `torchsig==2.2.0` y `torchaudio==2.11.1+cpu` instalados sin conflictos (`pip check` limpio). `mlflow` no se instaló por ser redundante frente a SQLite WAL + SHA-256 y requerir downgrade de `cryptography` (`51.0.1 -> <51`).
- **GNU Radio:** candidato `3.10.12.0-6` disponible en `apt`, pero no instalado en el sistema (`sudo` requiere contraseña interactiva). Los scripts y flowgraphs de `gnuradio_examples/` y el adaptador `rfml_mcp.core.gnuradio` están listos, pero la captura en vivo requiere ejecutar `sudo apt-get update && sudo apt-get install -y gnuradio`.
