import json
import re
import html
from pathlib import Path
from typing import Dict, List, Any, Iterable

from markdown_it import MarkdownIt
from markdown_it.token import Token

# Inicializa el parser CommonMark para Markdown
# Esto nos permite analizar la estructura del documento (headings, bloques de código, etc.)
MD = MarkdownIt("commonmark")

# -------------------------------------------------------------------------
# Extracción y normalización de enlaces (mejorada)
# -------------------------------------------------------------------------
# Motivación:
# - El enfoque regex puro tiende a capturar "ruido" (e.g., '"><img', '</a>')
# - En repos reales (FastAPI, freeCodeCamp) hay badges y HTML embebido
# - Usar tokens de markdown-it permite extraer href/src de manera estructurada
# -------------------------------------------------------------------------

# Fallback regex para URLs directas en texto (por si no aparecen como tokens de link/image)
URL_RE = re.compile(r"\bhttps?://[^\s<>()\]]+")

# Extraer href="..." de HTML embebido en Markdown (html_inline / html_block)
HREF_RE = re.compile(r'href=["\']([^"\']+)["\']', re.IGNORECASE)


def normalize_link(url: str) -> str:
    """
    Normaliza un link de forma agresiva para eliminar ruido residual de HTML/Markdown.

    Acciones:
    - decodifica HTML entities
    - recorta comillas, paréntesis y signos de cierre comunes
    - elimina fragmentos HTML como </a>, <img ...>
    - corta cualquier resto después de espacios o signos de markup
    """
    import html
    import re

    # Decodifica entidades HTML y limpia extremos
    url = html.unescape(url).strip()
    url = url.strip('\'"()[]<>')

    # Elimina fragmentos HTML comunes
    url = re.sub(r'</?a.*?>', '', url, flags=re.IGNORECASE)
    url = re.sub(r'<img.*?>', '', url, flags=re.IGNORECASE)

    # Corta si queda "basura" después de espacios o comillas
    url = re.split(r'[\s"\'>]', url)[0]

    # Recorte final de puntuación colgante
    url = url.rstrip(".,;:`")

    

    return url


TAG_RE = re.compile(r"<[^>]+>")

def strip_html(text: str) -> str:
    """
    Elimina tags HTML simples dentro de un string (e.g., <a ...>Texto</a>).
    Útil para normalizar headings que contienen HTML embebido.
    """
    return TAG_RE.sub("", text).strip()


def extract_links_from_tokens(tokens: List[Token], raw_text: str) -> List[str]:
    """
    Extrae enlaces de manera estructurada desde tokens de markdown-it.

    Soporta:
    - links: tokens 'link_open' (attr href)
    - imágenes: tokens 'image' (attr src)
    - HTML embebido: busca href="..." en tokens html_inline/html_block
    - fallback: URLs directas en el texto (regex)

    Parameters
    ----------
    tokens : List[Token]
        Tokens devueltos por markdown-it al parsear el documento.
    raw_text : str
        Texto original completo (usado como fallback para URLs sueltas).

    Returns
    -------
    List[str]
        Lista de enlaces normalizados, deduplicados y preservando orden.
    """
    links: List[str] = []

    # 1) Extracción estructural desde tokens
    for t in tokens:
        if t.type == "link_open":
            href = t.attrGet("href")
            if href:
                links.append(normalize_link(href))

        elif t.type == "image":
            src = t.attrGet("src")
            if src:
                links.append(normalize_link(src))

        elif t.type in {"html_inline", "html_block"}:
            # Extrae href="..." si aparece dentro de HTML embebido
            for m in HREF_RE.finditer(t.content):
                links.append(normalize_link(m.group(1)))

    # 2) Fallback: URLs directas en el texto (por si no fueron detectadas como tokens)
    for m in URL_RE.finditer(raw_text):
        links.append(normalize_link(m.group(0)))

    # 3) Deduplicar preservando el orden
    seen = set()
    deduped: List[str] = []
    for l in links:
        if l and l not in seen:
            seen.add(l)
            deduped.append(l)

    return deduped


# -------------------------------------------------------------------------
# RST: mantenemos heurística simple por ahora (suficiente para baseline)
# -------------------------------------------------------------------------
# Expresión regular para capturar:
# - URLs directas (http/https)
# - Enlaces estilo Markdown: [texto](url)
# Nota: En RST real hay más variantes, pero para esta fase se usa baseline.
LINK_RE = re.compile(r"\bhttps?://\S+|\[[^\]]+\]\([^)]+\)")


def extract_links_from_text(text: str) -> List[str]:
    """
    Extrae enlaces del texto plano mediante regex (baseline).

    Soporta:
    - URLs directas: https://example.com
    - Enlaces Markdown: [texto](https://example.com)

    Nota:
    - Para Markdown/MDX preferimos extracción estructurada vía tokens (extract_links_from_tokens).
    - Para RST mantenemos esta heurística como baseline.

    Parameters
    ----------
    text : str
        Contenido completo del documento.

    Returns
    -------
    List[str]
        Lista de enlaces encontrados en el texto.
    """
    return [normalize_link(m.group(0)) for m in LINK_RE.finditer(text)]


def parse_markdown(text: str) -> Dict[str, Any]:
    """
    Parsea un documento Markdown y extrae su estructura básica.

    Extrae:
    - Headings (nivel y título)
    - Conteo de bloques de código
    - Enlaces (mejorado: token-based extraction + normalización)

    Parameters
    ----------
    text : str
        Contenido del archivo Markdown.

    Returns
    -------
    Dict[str, Any]
        Diccionario con:
        - headings: lista de {level, title}
        - code_blocks: número de bloques de código
        - links: lista de enlaces encontrados (normalizados y deduplicados)
    """
    tokens = MD.parse(text)

    headings = []
    code_blocks = 0

    i = 0
    # Recorremos los tokens generados por markdown-it
    while i < len(tokens):
        t = tokens[i]

        # Detecta apertura de encabezado (h1, h2, h3, etc.)
        if t.type == "heading_open":
            # Ejemplo: h1 -> nivel 1, h2 -> nivel 2
            level = int(t.tag[1])

            # El siguiente token suele contener el texto del heading
            title = ""
            if i + 1 < len(tokens) and tokens[i + 1].type == "inline":
                title = strip_html(tokens[i + 1].content.strip())

            headings.append({"level": level, "title": title})

        # Detecta bloques de código tipo ``` o indentados
        elif t.type in {"fence", "code_block"}:
            code_blocks += 1

        i += 1

    # Extrae enlaces usando tokens (mucho más limpio que regex en Markdown real)
    links = extract_links_from_tokens(tokens, text)

    return {
        "headings": headings,
        "code_blocks": code_blocks,
        "links": links,
    }


def parse_rst(text: str) -> Dict[str, Any]:
    """
    Parsea un documento reStructuredText (RST) usando heurísticas simples.

    Estrategia:
    - Headings: detecta líneas subrayadas con ===, ---, ~~~, etc.
    - Bloques de código: busca directivas '.. code-block::' o uso de '::'
    - Enlaces: regex baseline + normalización

    Parameters
    ----------
    text : str
        Contenido del archivo RST.

    Returns
    -------
    Dict[str, Any]
        Diccionario con:
        - headings: lista de {level, title}
        - code_blocks: número estimado de bloques de código
        - links: lista de enlaces encontrados
    """
    headings = []
    code_blocks = 0

    lines = text.splitlines()

    # Detecta encabezados basados en subrayado
    for idx in range(len(lines) - 1):
        line = lines[idx].strip()
        underline = lines[idx + 1].strip()

        # Si la línea siguiente es un "underline" del mismo largo con símbolos típicos de RST
        if (
            line
            and underline
            and len(underline) >= len(line)
            and set(underline) <= set("=-~^*+#")
        ):
            headings.append({"level": 0, "title": line})

    # Conteo heurístico de bloques de código
    code_blocks += text.count(".. code-block::")
    code_blocks += text.count("::\n")

    # Extrae enlaces (baseline) + normalización
    links = extract_links_from_text(text)

    return {
        "headings": headings,
        "code_blocks": code_blocks,
        "links": links,
    }


def iter_manifest(manifest_path: Path) -> Iterable[Dict[str, Any]]:
    """
    Itera sobre un archivo manifest JSON.

    El manifest debe ser una lista de objetos donde cada objeto representa
    un archivo documental con metadatos (path, ext, language, hash, etc.).

    Parameters
    ----------
    manifest_path : Path
        Ruta al archivo JSON del manifest.

    Yields
    ------
    Dict[str, Any]
        Cada entrada del manifest como diccionario.
    """
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Cargamos cada línea como un objeto independiente
            yield json.loads(line)


def parse_from_manifest(
    manifest_path: Path, repo_root: Path, out_jsonl: Path
) -> int:
    """
    Ejecuta parsing estructural sobre los documentos listados en un manifest.

    Flujo:
    1. Lee el manifest JSON
    2. Para cada archivo documental:
       - Reconstruye la ruta completa en el repositorio local
       - Parsea Markdown o RST
       - Extrae estructura (headings, bloques de código, enlaces)
    3. Guarda cada resultado como una línea JSON (JSONL)

    Parameters
    ----------
    manifest_path : Path
        Ruta al archivo manifest JSON.
    repo_root : Path
        Ruta raíz del repositorio clonado localmente.
    out_jsonl : Path
        Archivo de salida en formato JSON Lines (.jsonl).

    Returns
    -------
    int
        Número total de documentos procesados.
    """
    # Crea carpetas de salida si no existen
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    count = 0

    with out_jsonl.open("w", encoding="utf-8") as out:
        for item in iter_manifest(manifest_path):
            # Ruta relativa dentro del repo
            rel_path = Path(item["path"])
            full_path = repo_root / rel_path

            ext = item.get("ext", "").lower()

            # Solo parseamos Markdown y RST en esta fase
            if ext not in {".md", ".mdx", ".rst"}:
                continue

            # Si el archivo no existe localmente, lo saltamos
            if not full_path.exists():
                continue

            # Lee el contenido del archivo de forma tolerante a errores
            text = full_path.read_text(encoding="utf-8", errors="ignore")

            # Selecciona parser según tipo
            if ext in {".md", ".mdx"}:
                parsed = parse_markdown(text)
            else:
                parsed = parse_rst(text)

            # Construye el registro estructurado
            record = {
                "repo": item["repo"],
                "path": item["path"],
                "ext": ext,
                "language": item.get("language", "unknown"),
                "hash": item.get("hash"),
                "size_bytes": item.get("size_bytes"),
                **parsed,
            }

            # Guarda como una línea JSON
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    return count
