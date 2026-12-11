---
name: rfml-gnuradio-integration
description: Integrar capturas IQ de GNU Radio mediante workspace compartido, SigMF, manifiestos y contratos MCP reales.
---
# Integración Desacoplada con GNU Radio

1. **Entornos separados**: GNU Radio utiliza los bindings del sistema (`/usr/bin/python3`) y nunca se instala dentro del `.venv` de PyTorch/RFML. Ambos servidores comparten el directorio `RFML_WORKSPACE`.
2. **Inspección de capacidades**: verifica disponibilidad local con `gnuradio_status`. Si existe un servidor MCP externo de GNU Radio, inspecciona su `tools/list` real con `gnuradio_inspect_mcp_contract` antes de invocar cualquier herramienta; nunca inventes herramientas externas.
3. **Formato de intercambio preferido**:
   - Usa pares SigMF (`.sigmf-meta` + `.sigmf-data`, p. ej. `cf32_le`) con `core:sample_rate`, `core:datatype`, `rfml:session_id`, `rfml:modulation` y `rfml:snr_db`.
   - Para `blocks.file_sink` binarios sin cabecera, exige siempre un manifiesto `.manifest.json` explícito con `dtype`, `sample_rate_hz`, `session_id` y etiqueta.
4. **Importación y trazabilidad**: usa `gnuradio_import_workspace` o `signal_import`. Si GNU Radio no está instalado en el host actual, usa los flowgraphs de `gnuradio_examples/` en un host con GNU Radio o genera capturas de prueba explícitamente etiquetadas con `signal_generate_synthetic` (`source="synthetic_reference_rf"`).
