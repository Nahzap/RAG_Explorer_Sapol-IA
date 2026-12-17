"""Themes, concept retrieval, embedding rank, and the three questions Qwen writes."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor

import requests
from ddgs import DDGS

_OLLAMA = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
_CHAT_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:9b")
_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
_QUERY_COUNT = 3
THEMES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Salud",
        (
            "Medicina",
            "Veterinaria",
            "Enfermería",
            "Farmacia",
            "Odontología",
            "Nutrición",
            "Salud pública",
            "Epidemiología",
            "Neurociencia",
        ),
    ),
    (
        "Ciencias",
        (
            "Ciencias físicas",
            "Matemáticas",
            "Biología",
            "Química",
            "Astronomía",
            "Geología",
            "Genética",
            "Ecología",
            "Estadística",
        ),
    ),
    (
        "Técnica",
        (
            "Ingeniería",
            "Arquitectura",
            "Urbanismo",
            "Tecnología",
            "Ciencias de la computación",
            "Inteligencia artificial",
            "Robótica",
            "Electrónica",
            "Energía",
            "Ciencia de materiales",
            "Aeronáutica",
            "Biotecnología",
            "Ciencia de datos",
        ),
    ),
    ("Formación", ("Pedagogía", "Educación", "Didáctica", "Investigación")),
    (
        "Sociedad",
        (
            "Sociología",
            "Antropología",
            "Psicología",
            "Historia",
            "Filosofía",
            "Derecho",
            "Economía",
            "Ciencia política",
            "Geografía",
            "Periodismo",
            "Comunicación",
        ),
    ),
    (
        "Cultura",
        (
            "Lingüística",
            "Literatura",
            "Música",
            "Artes visuales",
            "Cine",
            "Diseño",
            "Arqueología",
        ),
    ),
)
_BLOCKED = ("pornograf", "xxx", "desnudo", "sexo explícito")
_NOISE = ("udec", "ucsc", "huawei", "pdf", "descarga", "gratis")

_WRITER = """Escribes preguntas que vale la pena hacer sobre un tópico.
Recibes, para cada tópico, los conceptos que quedaron más cerca de lo esencial.
Escribe exactamente 3 preguntas en castellano por tópico.
Cada pregunta apunta a un concepto distinto: un hecho, una causa, una comparación o una consecuencia.
Son específicas. No sirven "explícame el tema", "por qué importa" ni "dame un ejemplo y la fórmula".
No menciones notas, fuentes, búsqueda ni web.
Responde solo con JSON de esta forma:
{"cards":[{"topic":"nombre","questions":["pregunta 1","pregunta 2","pregunta 3"]}]}
Mantén el mismo orden de los tópicos y el mismo nombre."""


def _clean(text: str) -> str:
    return " ".join(str(text).replace("_", " ").split())


def _blocked(text: str) -> bool:
    folded = text.casefold()
    return any(word in folded for word in _BLOCKED) or any(word in folded for word in _NOISE)


def _label(text: str) -> str:
    text = _clean(text)
    if len(text) > 180:
        text = text[:179].rstrip() + "…"
    if not text:
        return text
    return text[:1].upper() + text[1:]


def _safe(func, arg):
    try:
        return func(arg)
    except Exception:
        return []


def _passages(topic: str) -> list[str]:
    rows = DDGS(timeout=15).text(topic, region="wt-wt", max_results=5)
    found = []
    for row in rows or []:
        title = _clean(row.get("title") or "")
        body = _clean(row.get("body") or "")
        text = ". ".join(part for part in (title, body) if part)
        if len(text) > 40 and not _blocked(text):
            found.append(text[:420])
    return found


def _embed(texts: list[str]) -> list[list[float]]:
    response = requests.post(
        f"{_OLLAMA}/api/embed",
        json={"model": _EMBED_MODEL, "input": texts},
        timeout=120,
    )
    response.raise_for_status()
    vectors = response.json().get("embeddings") or []
    if len(vectors) != len(texts):
        raise RuntimeError("El modelo de embeddings no devolvió un vector por texto.")
    return vectors


def _cosine(left: list[float], right: list[float]) -> float:
    dot = norm_left = norm_right = 0.0
    for x_value, y_value in zip(left, right):
        dot += x_value * y_value
        norm_left += x_value * x_value
        norm_right += y_value * y_value
    if norm_left == 0 or norm_right == 0:
        return 0.0
    return dot / ((norm_left ** 0.5) * (norm_right ** 0.5))


def _closest(topic: str, passages: list[str], vectors: list[list[float]], query_at: int) -> list[str]:
    query = vectors[query_at]
    ranked = sorted(
        ((_cosine(query, vectors[index]), text) for index, text in enumerate(passages, start=query_at + 1)),
        reverse=True,
    )
    return [text for _score, text in ranked[:3]]


def _bundle_vectors(bundles: list[tuple[str, list[str]]]) -> list[list[float]]:
    texts: list[str] = []
    for topic, passages in bundles:
        texts.append(f"search_query: lo esencial y lo más relevante de {topic}")
        texts.extend(f"search_document: {passage}" for passage in passages)
    return _embed(texts)


def _relevant(bundles: list[tuple[str, list[str]]]) -> list[tuple[str, list[str]]]:
    vectors = _bundle_vectors(bundles)
    cursor = 0
    chosen = []
    for topic, passages in bundles:
        query_at = cursor
        cursor += 1 + len(passages)
        chosen.append((topic, _closest(topic, passages, vectors, query_at)))
    return chosen


def _writer_input(ranked: list[tuple[str, list[str]]]) -> str:
    blocks = []
    for topic, concepts in ranked:
        lines = "\n".join(f"- {concept}" for concept in concepts)
        blocks.append(f"Tópico: {topic}\nConceptos:\n{lines}")
    return "\n\n".join(blocks)


def _ask_questions(ranked: list[tuple[str, list[str]]], num_predict: int = 1800) -> str:
    response = requests.post(
        f"{_OLLAMA}/api/chat",
        json={
            "model": _CHAT_MODEL,
            "stream": False,
            "think": False,
            "format": "json",
            "messages": [
                {"role": "system", "content": _WRITER},
                {"role": "user", "content": _writer_input(ranked)},
            ],
            "options": {"temperature": 0.4, "num_predict": num_predict, "num_ctx": 8192},
        },
        timeout=180,
    )
    response.raise_for_status()
    return str(response.json().get("message", {}).get("content") or "")


def _questions_from(raw: str, topics: list[str]) -> dict[str, list[str]]:
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end < start:
        return {}
    payload = json.loads(raw[start : end + 1])
    cards = payload.get("cards") if isinstance(payload, dict) else None
    if not isinstance(cards, list):
        return {}
    by_name: dict[str, list[str]] = {}
    ordered: list[list[str]] = []
    for card in cards:
        if not isinstance(card, dict):
            continue
        questions = [
            _clean(item)
            for item in card.get("questions") or []
            if _clean(str(item)) and not _blocked(str(item))
        ]
        ordered.append(questions)
        name = _clean(str(card.get("topic") or "")).casefold()
        if name:
            by_name[name] = questions
    mapped: dict[str, list[str]] = {}
    for index, topic in enumerate(topics):
        questions = by_name.get(topic.casefold()) or (ordered[index] if index < len(ordered) else [])
        unique = []
        seen: set[str] = set()
        for question in questions:
            key = question.casefold()
            if key in seen:
                continue
            seen.add(key)
            unique.append(question)
        if len(unique) >= _QUERY_COUNT:
            mapped[topic.casefold()] = unique[:_QUERY_COUNT]
    return mapped


def _card(topic: str, questions: list[str]) -> dict:
    return {
        "topic": _label(topic),
        "items": [{"label": _label(question), "prompt": _label(question)} for question in questions],
    }


def _concepts(theme: str) -> list[str]:
    queries = (theme, f"conceptos fundamentales de {theme}", f"avances en {theme}")
    with ThreadPoolExecutor(max_workers=len(queries)) as pool:
        batches = list(pool.map(lambda query: _safe(_passages, query), queries))
    seen: set[str] = set()
    passages: list[str] = []
    for batch in batches:
        if not isinstance(batch, list):
            continue
        for text in batch:
            key = text.casefold()
            if key in seen:
                continue
            seen.add(key)
            passages.append(text)
    return passages[:8]


def questions_for(theme: str) -> dict:
    """Three questions for one chosen field, from the concepts closest to it."""
    passages = _concepts(theme)
    if not passages:
        raise RuntimeError(f"No encontré conceptos para {theme}.")
    ranked = _relevant([(theme, passages)])
    topics = [theme]
    questions: dict[str, list[str]] = {}
    for _attempt in range(2):
        questions = _questions_from(_ask_questions(ranked, num_predict=700), topics)
        if theme.casefold() in questions:
            break
    found = questions.get(theme.casefold())
    if not found:
        raise RuntimeError(f"No pude redactar tres preguntas de {theme}.")
    return _card(theme, found)
