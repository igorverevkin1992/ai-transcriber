"""Автосверка ИИ-стенограммы с человеческим эталоном (оба — DOCX этого формата).

Метрики:
- ``wer`` — доля пословных ошибок текста реплик (без регистра, ё/е,
  пунктуации и встроенных таймкодов; выравнивание — difflib, приближённо);
- ``speaker_accuracy`` — доля совпавших слов, приписанных «тому же» спикеру.
  Метки сравниваются через оптимальное соответствие (у ИИ «КЕ», у эталона
  «БЯ» — это один человек), плюс ``speaker_mapping`` и ``label_match`` — совпали
  ли сами подписи;
- ``tc_*`` — расхождение таймкодов начала реплик (секунды) по выровненным
  репликам: медиана, среднее, максимум и доля в пределах ±2 с;
- счётчики реплик и маркеров «(Технические моменты…)».
"""

import re
import statistics
from difflib import SequenceMatcher
from pathlib import Path

_TC_RE = re.compile(r"\b(\d\d):(\d\d):(\d\d):(\d\d)\b")
_LINE_RE = re.compile(r"^(\d\d:\d\d:\d\d:\d\d)\s+(.*)$", re.DOTALL)
_SPEAKER_RE = re.compile(r"^([^\s:()][^:()]{0,40}?):\s*(.*)$", re.DOTALL)
_WORD_RE = re.compile(r"[a-zа-я0-9]+")
_MARKER = "(Технические моменты"


def _tc_seconds(tc: str, fps: int) -> float:
    h, m, s, f = (int(x) for x in tc.split(":"))
    return h * 3600 + m * 60 + s + f / fps


def _norm_words(text: str) -> list[str]:
    text = _TC_RE.sub(" ", text).lower().replace("ё", "е")
    return _WORD_RE.findall(text)


def parse_transcript(path) -> dict:
    """DOCX → {"turns": [{"tc", "speaker", "text"}], "markers": int}."""
    from docx import Document
    turns, markers = [], 0
    for para in Document(str(path)).paragraphs:
        line = para.text.strip()
        m = _LINE_RE.match(line)
        if not m:
            continue
        tc, rest = m.group(1), m.group(2).strip()
        if rest.startswith(_MARKER):
            markers += 1
            continue
        sm = _SPEAKER_RE.match(rest)
        if not sm:
            continue
        turns.append({"tc": tc, "speaker": sm.group(1).strip(), "text": sm.group(2)})
    return {"turns": turns, "markers": markers}


def _flatten(turns: list[dict]) -> tuple[list[str], list[str], list[int]]:
    words, speakers, turn_idx = [], [], []
    for i, t in enumerate(turns):
        for w in _norm_words(t["text"]):
            words.append(w)
            speakers.append(t["speaker"])
            turn_idx.append(i)
    return words, speakers, turn_idx


def compare(ai_path, ref_path, fps: int = 25) -> dict:
    ai, ref = parse_transcript(ai_path), parse_transcript(ref_path)
    a_words, a_spk, a_turn = _flatten(ai["turns"])
    r_words, r_spk, r_turn = _flatten(ref["turns"])

    sm = SequenceMatcher(a=r_words, b=a_words, autojunk=False)
    errors = 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "replace":
            errors += max(i2 - i1, j2 - j1)
        elif op == "delete":
            errors += i2 - i1
        elif op == "insert":
            errors += j2 - j1
    wer = errors / max(1, len(r_words))

    pairs = []  # (ref_word_idx, ai_word_idx) совпавших слов
    for block in sm.get_matching_blocks():
        pairs.extend((block.a + k, block.b + k) for k in range(block.size))

    # Соответствие меток: по совместной встречаемости, жадно один-к-одному.
    co: dict[tuple[str, str], int] = {}
    for ri, ai_i in pairs:
        key = (a_spk[ai_i], r_spk[ri])
        co[key] = co.get(key, 0) + 1
    mapping: dict[str, str] = {}
    used_ref: set[str] = set()
    for (a_lab, r_lab), _ in sorted(co.items(), key=lambda kv: -kv[1]):
        if a_lab not in mapping and r_lab not in used_ref:
            mapping[a_lab] = r_lab
            used_ref.add(r_lab)
    correct = sum(1 for ri, ai_i in pairs if mapping.get(a_spk[ai_i]) == r_spk[ri])
    speaker_accuracy = correct / max(1, len(pairs))

    # Таймкоды: для каждой реплики эталона — реплика ИИ, где оказалось её
    # первое совпавшее слово.
    first_ref_word: dict[int, int] = {}
    for idx, t in enumerate(r_turn):
        first_ref_word.setdefault(t, idx)
    ref_to_ai = dict(pairs)
    diffs = []
    for t_idx, w_idx in first_ref_word.items():
        ai_w = ref_to_ai.get(w_idx)
        if ai_w is None:
            continue
        ai_turn = ai["turns"][a_turn[ai_w]]
        diffs.append(_tc_seconds(ai_turn["tc"], fps) - _tc_seconds(ref["turns"][t_idx]["tc"], fps))

    abs_diffs = [abs(d) for d in diffs]
    return {
        "wer": round(wer, 4),
        "ref_words": len(r_words),
        "ai_words": len(a_words),
        "speaker_accuracy": round(speaker_accuracy, 4),
        "speaker_mapping": mapping,
        "label_match": all(a == r for a, r in mapping.items()) if mapping else False,
        "tc_aligned_turns": len(diffs),
        "tc_median_s": round(statistics.median(diffs), 2) if diffs else None,
        "tc_mean_s": round(statistics.mean(diffs), 2) if diffs else None,
        "tc_max_abs_s": round(max(abs_diffs), 2) if abs_diffs else None,
        "tc_within_2s": round(sum(d <= 2 for d in abs_diffs) / len(abs_diffs), 4) if abs_diffs else None,
        "ai_turns": len(ai["turns"]),
        "ref_turns": len(ref["turns"]),
        "ai_markers": ai["markers"],
        "ref_markers": ref["markers"],
    }


def format_report(m: dict, title: str = "") -> str:
    lines = [f"== {title} ==" if title else "== Сверка с эталоном =="]
    lines.append(f"Текст:     WER {m['wer']:.1%} ({m['ref_words']} слов эталона, {m['ai_words']} у ИИ)")
    mapping = ", ".join(f"{a}→{r}" for a, r in m["speaker_mapping"].items()) or "—"
    lines.append(f"Спикеры:   {m['speaker_accuracy']:.1%} слов у верного спикера; "
                 f"соответствие меток: {mapping}"
                 f"{'' if m['label_match'] else ' (подписи отличаются)'}")
    if m["tc_aligned_turns"]:
        lines.append(f"Таймкоды:  медиана {m['tc_median_s']:+.1f} c, макс |{m['tc_max_abs_s']:.1f}| c, "
                     f"в пределах ±2 c — {m['tc_within_2s']:.0%} ({m['tc_aligned_turns']} реплик)")
    lines.append(f"Реплики:   ИИ {m['ai_turns']} / эталон {m['ref_turns']}; "
                 f"маркеры ИИ {m['ai_markers']} / эталон {m['ref_markers']}")
    return "\n".join(lines)


def compare_dir(directory, fps: int = 25) -> list[tuple[str, dict]]:
    """Пакетная сверка: пары «<имя>.docx» + «<имя>_эталон.docx» в папке."""
    directory = Path(directory)
    out = []
    for ref in sorted(directory.glob("*_эталон.docx")):
        ai = ref.with_name(ref.name.replace("_эталон.docx", ".docx"))
        if ai.exists():
            out.append((ai.stem, compare(ai, ref, fps)))
    return out
