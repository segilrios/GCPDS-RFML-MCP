# Referencias y reutilización

Fuentes consultadas para el diseño (revisión documental 2026-12-11). No se ha comprobado interoperabilidad ejecutando repositorios externos. Antes de copiar código comprobar licencia, dependencias y commit; fijar el SHA usado y documentar atribución. Preferir integrar bibliotecas antes que copiar implementaciones completas.

| Fuente | Qué estudiar/reutilizar |
|---|---|
| https://github.com/dramirezbe/GCPDS-Syntropy | `milestone/final-milestone-alignment.md`, `M2_class.md`, `notebooks/m1_1_minimal_training_harness.ipynb`: límites, pedagogía y engine baseline. |
| https://github.com/modelcontextprotocol/python-sdk | API tools/resources/stdio; seed usa SDK v1 (`mcp<2`) por compatibilidad con FastMCP v1. La línea v2 es actual y cambió imports; migración separada: https://py.sdk.modelcontextprotocol.io/v2/migration/ ; docs v1 https://py.sdk.modelcontextprotocol.io/v1/ |
| https://github.com/andylbrummer/math-mcp | Neural MCP como referencia de API de redes y experimentos, no dependencia obligatoria. |
| https://github.com/yoelbassin/gr-mcp | Servidor GNU Radio, generación/control de pipelines; verificar tools/list y artefactos reales. |
| https://github.com/Pranav-d33/gnuradio-mcp-server | Variante de servidor asociada a flowgraph GNU Radio; verificar interfaz y entorno. |
| https://github.com/TorchDSP/torchsig | RFML datasets, transforms y modelos; usar adapter opcional, fijar versión. |
| https://github.com/IQTLabs/rfml | Entrenamiento IQ y espectrogramas desde SigMF. |
| https://github.com/sigmf/SigMF | Especificación de captura, metadata, datatype y anotaciones. |
| https://arxiv.org/abs/1602.04105 | O'Shea, Corgan y Clancy (2016), Convolutional Radio Modulation Recognition Networks. Justificación temporal IQ. |
| https://pubs.gnuradio.org/index.php/grcon/article/view/132 | Large Scale Radio Frequency Signal Classification (2022), TorchSig/Sig53. |
| https://pubs.gnuradio.org/index.php/grcon/article/view/147 | GRCon 2024: bloque GNU Radio y herramientas de espectrogramas. |
| https://events.gnuradio.org/event/28/contributions/880/ | GRCon 2026: TorchSig v2.x y evolución RFML reproducible. |
| https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv1d.html | Parámetros y formas de Conv1D. |
| https://docs.pytorch.org/get-started/locally/ | Instalación CPU/CUDA según plataforma. |
| https://optuna.readthedocs.io/en/stable/ | Optimización acotada y pruning. |
| https://onnxruntime.ai/docs/get-started/with-python.html | Inferencia ONNX y paridad. |

MLflow puede incorporarse si SQLite y artifacts no bastan: https://mlflow.org/. Jinja2 y nbformat para exportación pedagógica. No instalar todos los repositorios MCP de referencia: podrían tener contratos incompatibles o solapados. El MCP GNU Radio concreto del curso aún debe identificarse.
