# RAG Explorer Sapol-IA

Versión **1c**.

Conversación local para estudiar. Se elige una temática y, debajo, aparecen tres preguntas escritas para ese campo. Al pulsar una, el texto queda en el cuadro del prompt y se puede enviar.

## Servicios necesarios

Hacen falta tres cosas en marcha, en la misma máquina:

1. **Python 3.12.** Es la versión con la que se probó esta entrega.
2. **[Ollama](https://ollama.com/)**, escuchando en `http://localhost:11434`.
3. **Dos modelos locales**, descargados en Ollama:
   - `qwen3.5:9b` redacta las preguntas y responde el chat.
   - `nomic-embed-text` ordena los conceptos de la temática y se queda con los más cercanos.

Además, la redacción de las preguntas consulta textos públicos a través de DuckDuckGo (`ddgs`). Sin salida a internet esa parte no puede armar las tres preguntas. La respuesta del chat también usa esa consulta para afinar el contenido. La interfaz no muestra enlaces ni fuentes.

## Instalación

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

En macOS o Linux el entorno se activa con `source .venv/bin/activate`.

`requirements.txt` fija solo lo que importa la aplicación. El resto lo resuelve `pip`.

## Modelos

Con Ollama ya instalado:

```powershell
ollama pull qwen3.5:9b
ollama pull nomic-embed-text
```

Si Ollama no está sirviendo:

```powershell
ollama serve
```

## Ejecución

```powershell
python llm_chat.py
```

Abre `http://127.0.0.1:7860`.

La primera pregunta de una temática tarda un momento: se reúnen conceptos, se comparan con los embeddings y Qwen escribe las tres preguntas. **Otras preguntas** repite ese recorrido para la temática que esté elegida.

Al pulsar una de esas tres preguntas, se envía sola. La respuesta aparece en el cuadro de arriba, encima de las temáticas.

## Versión local

Capturas de la interfaz corriendo en local:

![Cuadro de respuestas](capturas/01-cuadro-respuestas.png)

![Preguntas bajo la temática](capturas/02-preguntas.png)

![Respuesta enviada](capturas/03-respuesta.png)

## Variables de entorno

| Variable | Valor por defecto | Uso |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://localhost:11434` | Dirección de Ollama |
| `OLLAMA_MODEL` | `qwen3.5:9b` | Modelo de chat y de preguntas |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Modelo de embeddings |

## Archivos

| Archivo | Papel |
| --- | --- |
| `llm_chat.py` | Interfaz y respuesta del chat |
| `suggestions.py` | Temáticas, conceptos, embeddings y las tres preguntas |
| `local_llm.py` | Cliente de chat contra Ollama, con el razonamiento interno apagado |
| `requirements.txt` | Dependencias directas, con versión fija |
