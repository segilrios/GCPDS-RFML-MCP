# Instrucciones para el agente de implementación

Actúa como ingeniero Python, DSP/RF, PyTorch y MCP. Tu misión es completar un servidor MCP robusto para construir y entrenar CNN configurables sobre señales GNU Radio, alineado con los milestones M1–M3 de Syntropy.

## Reglas obligatorias
- Lee todos los documentos numerados y `INSTALACION.md` antes de modificar el código. Usa el núcleo existente como seed, no como implementación completa.
- Mantén `core` independiente del transporte. No se requiere un LLM ni una clave API para ejecutar el motor. Mantén CLI y MCP sobre las mismas funciones.
- Configuración declarativa tipada (Pydantic, extra forbid); registro explícito de capas, activaciones, optimizadores y pérdidas. No eval/exec ni imports arbitrarios desde JSON. No permitir rutas externas ni deserializar checkpoints ajenos.
- El usuario decide objetivos y presupuesto. El LLM propone; código determinista valida y ejecuta. No inventar etiquetas, SNR, metadatos, métricas ni resultados. No prometer exactitud universal.
- Perfil de curso por defecto: 250000 parámetros, 7200 s, batch<=256, épocas<=20. Límites de memoria, ventanas y concurrencia explícitos. Perfiles experimentales solo con autorización.
- División por sesión antes de ventanear capturas continuas; test bloqueado hasta selección final; no aumentar datos de validación/test aleatoriamente. Preservar potencia original y orden I,Q. Comparaciones con particiones congeladas.
- Mantener resultados inmutables y trazables. Cambiar configuración crea nuevo identificador. Checkpoints y artefactos atómicos; hash de dataset y configuración; semilla y versiones.
- STDIO: no logs por stdout, usar stderr. No registrar una herramienta como disponible antes de implementarla y probarla. Errores estructurados sin secretos ni rutas no autorizadas.
- Usar código sencillo, legible, modular; tests de unidad, integración y E2E. Generar documentación y notebook pedagógico reproducible; no saturar comentarios.
- No editar o instalar en el sistema global; trabajar en `.venv`. GNU Radio vive en su propio entorno. No modificar repositorio remoto sin autorización; revisar divergencia main/develop y reglas Git Flow.

## Secuencia
1. Inventariar entorno, correr pruebas, verificar SDK y handshake con Inspector.
2. Completar fase de contratos y datasets; pruebas de fuga y formatos.
3. Endurecer constructor CNN1D y persistencia; verificar formas, parámetros, errores y memoria.
4. Implementar motor/worker y reanudación; overfit de un batch de etiquetas reales o synthetic con estructura.
5. Evaluación, exportación y E2E con GNU Radio por archivos.
6. Solo después ampliar Conv2D/STFT, Optuna y streaming según prioridades.

Para cada fase reportar archivos modificados, comandos ejecutados, evidencia de pruebas, riesgos y pendientes. Si falta MCP de GNU Radio, construir fixture reproducible claramente etiquetado y no declarar integración validada. No instalar dependencias opcionales sin necesidad. Consultar fuentes de `docs/07_referencias.md`; fijar versiones comprobadas y respetar licencias.
