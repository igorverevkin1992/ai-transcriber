"""Тесты автосверки ИИ-стенограммы с эталоном."""

from docx import Document

from backend.eval_reference import compare, compare_dir, format_report, parse_transcript


def _doc(path, lines):
    d = Document()
    for line in lines:
        d.add_paragraph(line)
    d.save(str(path))
    return path


REF = [
    "БАТЫРШИНА ЯНА – БЯ,",
    "КАНАЕВА СВЕТЛАНА – КС.",
    "",
    "21:23:17:00 (Технические моменты)",
    "21:24:22:00 БЯ: Светлана, мы сейчас находимся в знаковом месте.",
    "21:24:54:00 КС: Я не могу сказать, что очень легко. 21:25:10:00 Переживала, конечно.",
    "21:28:18:00 БЯ: Всей семьёй?",
    "21:28:19:00 КС: Нет, нет.",
]


def test_identical_documents_perfect(tmp_path):
    p = _doc(tmp_path / "ref.docx", REF)
    m = compare(p, p)
    assert m["wer"] == 0
    assert m["speaker_accuracy"] == 1.0
    assert m["label_match"] is True
    assert m["tc_median_s"] == 0 and m["tc_within_2s"] == 1.0
    assert m["ref_markers"] == 1 and m["ref_turns"] == 4


def test_relabeled_and_shifted(tmp_path):
    ai = _doc(tmp_path / "ai.docx", [
        "Канаева Евгения – КЕ",
        "21:23:17:00 (Технические моменты. Съемка обсуждения)",
        "21:24:20:00 КЕ: Светлана, мы сейчас находимся в знаковом месте.",
        "21:24:53:00 С: Я не могу сказать, что очень легко. Переживала, конечно.",
        # склейка: ответ гостьи ушёл ведущей
        "21:28:17:00 КЕ: Всей семьей? Нет, нет.",
    ])
    ref = _doc(tmp_path / "ref.docx", REF)
    m = compare(ai, ref)
    assert m["wer"] == 0  # ё/е, встроенный ТК и пунктуация не считаются ошибками
    assert m["speaker_mapping"] == {"С": "КС", "КЕ": "БЯ"}
    assert m["label_match"] is False
    assert 0.8 < m["speaker_accuracy"] < 1.0  # «Нет, нет.» у неверного спикера
    assert m["tc_median_s"] < 0 and m["tc_max_abs_s"] <= 2
    assert m["ai_turns"] == 3 and m["ref_turns"] == 4


def test_text_errors_counted(tmp_path):
    ref = _doc(tmp_path / "ref.docx", ["00:00:01:00 А: раз два три четыре"])
    ai = _doc(tmp_path / "ai.docx", ["00:00:01:00 А: раз пять три"])
    assert compare(ai, ref)["wer"] == 0.5  # замена + пропуск из 4 слов


def test_parse_skips_legend_and_markers(tmp_path):
    p = _doc(tmp_path / "r.docx", REF)
    parsed = parse_transcript(p)
    assert parsed["markers"] == 1
    assert [t["speaker"] for t in parsed["turns"]] == ["БЯ", "КС", "БЯ", "КС"]


def test_report_and_dir(tmp_path):
    _doc(tmp_path / "ф14.docx", REF)
    _doc(tmp_path / "ф14_эталон.docx", REF)
    results = compare_dir(tmp_path)
    assert [name for name, _ in results] == ["ф14"]
    text = format_report(results[0][1], "ф14")
    assert "WER 0.0%" in text and "Таймкоды" in text
