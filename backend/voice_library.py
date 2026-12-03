"""Библиотека голосов постоянных участников (ведущие, авторы, постоянные гости).

Диаризация pyannote выдаёт для каждого кластера голосовой эмбеддинг. Запомнив
эмбеддинг человека один раз (кнопка «Запомнить голос» / POST
/projects/{pid}/voices), в новых файлах его голос узнаётся по косинусному
сходству — без эвристик по вопросам и обращениям. Роль ``host`` делает голос
интервьюером (имя «АЗК» — закадровый автор без имени в легенде).

Хранилище — JSON-файл (``VOICE_LIBRARY_PATH``); у голоса копится до
``_MAX_SAMPLES`` эмбеддингов из разных съёмок: сравнение идёт с лучшим образцом,
что устойчиво к смене микрофона и помещения.
"""

import json
import math
import threading
from pathlib import Path

from backend.config import VOICE_LIBRARY_PATH, VOICE_MATCH_THRESHOLD, logger

_MAX_SAMPLES = 10
_ROLES = {"host", "guest"}
_lock = threading.Lock()


def _path() -> Path:
    return Path(VOICE_LIBRARY_PATH)


def load() -> list[dict]:
    """Все голоса: [{"name", "role", "embeddings": [[float, …], …]}]."""
    p = _path()
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("Библиотека голосов повреждена (%s) — игнорируется", p)
        return []
    voices = data.get("voices") if isinstance(data, dict) else None
    return voices if isinstance(voices, list) else []


def _save(voices: list[dict]) -> None:
    p = _path()
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps({"voices": voices}, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def enroll(name: str, embedding: list[float], role: str = "guest") -> dict:
    """Добавить образец голоса (новый человек или ещё один образец к известному)."""
    name = (name or "").strip()
    if not name:
        raise ValueError("Пустое имя")
    if role not in _ROLES:
        raise ValueError(f"Роль должна быть одной из: {', '.join(sorted(_ROLES))}")
    if not embedding:
        raise ValueError("Пустой эмбеддинг")
    vec = [float(x) for x in embedding]
    with _lock:
        voices = load()
        for v in voices:
            if v.get("name") == name:
                v["role"] = role
                v["embeddings"] = (v.get("embeddings") or [])[-(_MAX_SAMPLES - 1):] + [vec]
                break
        else:
            voices.append({"name": name, "role": role, "embeddings": [vec]})
        _save(voices)
    return {"name": name, "role": role}


def remove(name: str) -> bool:
    with _lock:
        voices = load()
        kept = [v for v in voices if v.get("name") != name]
        if len(kept) == len(voices):
            return False
        _save(kept)
    return True


def summary() -> list[dict]:
    return [{"name": v.get("name"), "role": v.get("role", "guest"),
             "samples": len(v.get("embeddings") or [])} for v in load()]


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return -1.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else -1.0


def match(cluster_embeddings: dict[str, list[float]],
          threshold: float | None = None,
          voices: list[dict] | None = None) -> dict[str, dict]:
    """Сопоставить кластеры файла с библиотекой: {speaker_id: {name, role, score}}.

    Жадное взаимно-однозначное назначение по убыванию сходства: один человек —
    не более одного кластера и наоборот. Пары ниже порога не назначаются.
    """
    thr = VOICE_MATCH_THRESHOLD if threshold is None else threshold
    voices = load() if voices is None else voices
    if not voices or not cluster_embeddings:
        return {}
    pairs = []
    for sid, emb in cluster_embeddings.items():
        if not emb:
            continue
        for v in voices:
            best = max((_cosine(emb, s) for s in v.get("embeddings") or []), default=-1.0)
            if best >= thr:
                pairs.append((best, str(sid), v))
    pairs.sort(key=lambda p: -p[0])
    out: dict[str, dict] = {}
    used_names: set[str] = set()
    for score, sid, v in pairs:
        if sid in out or v.get("name") in used_names:
            continue
        out[sid] = {"name": v.get("name"), "role": v.get("role", "guest"),
                    "score": round(score, 3)}
        used_names.add(v.get("name"))
    return out
