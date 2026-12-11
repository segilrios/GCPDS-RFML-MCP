# Integración, uso y Git

## Interoperabilidad
El agente conecta dos servidores STDIO independientes y comparte `RFML_WORKSPACE` absoluto con el servidor GNU Radio. Si GNU Radio está en otro host, transferir archivo y metadata por mecanismo autorizado, verificar SHA256, registrar copia local. No enviar arrays por mensajes MCP. Inspeccionar nombres, schemas y formatos reales con tools/list antes de generar un flowgraph. No suponer que `signal_generate` existe. GNU Radio puede usar Python de sistema; el entorno PyTorch no necesita importar gnuradio para leer archivos. No usar `sudo pip`.

## Cliente MCP
Codex CLI (si instalado): `codex mcp add rfml-cnn --env RFML_WORKSPACE="$PWD/workspace" -- "$PWD/.venv/bin/python" -m rfml_mcp.server`; `codex mcp list`; reiniciar sesión. Alternativamente registrar el JSON de `examples/mcp_client.example.json`, reemplazando rutas absolutas, en el cliente que acepte `mcpServers`. No copiar un bloque de config JSON a un cliente TOML. Verificar `codex mcp add --help` si difiere la sintaxis de versión instalada. Usar `npx -y @modelcontextprotocol/inspector "$PWD/.venv/bin/python" -m rfml_mcp.server` con Node instalado. STDIO normal no presenta una interfaz web ni un prompt interactivo, el cliente lo lanza.

## Flujo objetivo del agente
1 environment_validate -> descubrir archivos GNU Radio -> signal_import y signal_inspect -> dataset_create/split/validate.
2 model_list_layers/templates -> model_create -> model_validate -> summary/cost. Mostrar arquitectura y presupuesto antes de entrenar.
3 training_configure -> training_run -> status -> report; detener/reanudar si necesario.
4 evaluation validation -> modificar arquitectura -> repetir con splits congelados -> selección final -> test autorizado -> export ONNX y código/notebook.

Ejemplo de instrucción: «Clasifica BPSK, QPSK, 16QAM, 64QAM usando IQ de 128 muestras; tres bloques conv, máximo 100k parámetros, compara kernels manteniendo dataset y SNR fijos». Si no hay datos, pedir capturas etiquetadas o generar synthetic explícitamente. No inventar resultados de tools no disponibles.

## Integración futura en repo
Leer `.agents/skills/git-flow/SKILL.md`, AGENTS.md del repo. Clonar repositorio en un directorio diferente, `git fetch origin --prune --tags`, `git log -1 origin/main` y `git log -1 origin/develop`, `git rev-list --left-right --count origin/main...origin/develop`. Si hay drift, reportarlo al propietario antes de proceder conforme a su skill. No fusionar automáticamente main/develop. Cuando autorizado: crear `feature/rfml-cnn-mcp` desde origin/develop; copiar proyecto a `mcp/rfml-cnn/`; conservar archivos existentes y no agregar .venv/datasets/checkpoints. Commits convencionales, PR contra develop. El acceso inspeccionado al repositorio fue de lectura; el usuario debe tener permiso de escritura o usar fork según autorización del propietario. No se han hecho operaciones remotas.
