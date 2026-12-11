# Instalación y ejecución en Linux (Ubuntu/Debian)

Ejecutar desde la carpeta del ZIP descomprimido. Python >=3.11; usar Python 3.11/3.12 si están disponibles. En fish usar `source .venv/bin/activate.fish` en vez de activate, o llamar directamente `.venv/bin/python`. Todos los paquetes Python se instalan en el entorno virtual.

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git unzip
cd GCPDS-RFML-MCP
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install 'torch>=2.5,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[rf,export,dev]'
python -m pip check
python -m pytest -q
python -m rfml_mcp.cli environment
python -m rfml_mcp.cli validate configs/compact_cnn.json
```

Si el sistema usa Python anterior a 3.11, instalar una versión adecuada mediante el gestor de la distribución o `uv python install 3.12; uv venv --python 3.12 .venv` (requiere uv previamente instalado). No mezclar pip del sistema.

## Lanzar MCP
```bash
export RFML_WORKSPACE="$PWD/workspace"
python -m rfml_mcp.server
```
STDIO espera mensajes de un cliente; no imprime menú ni abre navegador. Ctrl+C termina la ejecución manual. Para un agente, configurar rutas absolutas al ejecutable virtual; no hace falta lanzarlo manualmente cuando el cliente lo inicia. En fish usar `set -gx RFML_WORKSPACE "$PWD/workspace"`.

## Codex
```bash
codex mcp add rfml-cnn --env RFML_WORKSPACE="$PWD/workspace" -- "$PWD/.venv/bin/python" -m rfml_mcp.server
codex mcp list
```
Si el comando cambia según versión, usar `codex mcp add --help`. Entregar `AGENTS.md` al agente y abrir la carpeta como workspace del agente. El seed solo ofrece cuatro tools, no ejecuta entrenamientos todavía.

## Inspector opcional
Con Node.js/npm/npx instalados (versión soportada por Inspector):
```bash
npx -y @modelcontextprotocol/inspector "$PWD/.venv/bin/python" -m rfml_mcp.server
```

## Dependencias V2 opcionales
```bash
python -m pip install -e '.[optimize]'
```
TorchSig: consultar documentación y fijar versión compatible de forma separada; no instalar automáticamente junto con PyTorch sin comprobar constraints. MLflow opcional. GPU NVIDIA: ejecutar `nvidia-smi` y usar el comando de PyTorch oficial adecuado al driver/CUDA en un entorno nuevo, en lugar del paquete CPU. No instalar CUDA arbitrariamente.

## GNU Radio (solo si no está instalado)
GNU Radio se ejecuta separado; apt instala su aplicación y bindings de sistema, no dentro del venv de RFML. La integración inicial se hace por archivos.
```bash
sudo apt install -y gnuradio
/usr/bin/python3 -c 'from gnuradio import gr; print(gr.version())'
gnuradio-companion
```
Para un MCP de GNU Radio de terceros, seguir su documentación y usar otro venv; si requiere bindings de apt, puede requerir `/usr/bin/python3 -m venv --system-site-packages .venv-gnuradio`. El servidor concreto del curso no fue suministrado, por tanto no se puede dar un comando específico verificado para arrancarlo.

## Congelar entorno y repetir
```bash
python -m pip freeze > requirements.local.lock.txt
python -m pip check
```
Guardar también versión de Python, SO, dispositivo, origen de wheels PyTorch y hash de datasets. El lock obtenido corresponde a esa máquina; no afirmar portabilidad universal.
