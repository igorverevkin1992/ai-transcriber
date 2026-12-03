"""Тесты библиотеки голосов (узнавание постоянных ведущих по эмбеддингу)."""

from pathlib import Path

import pytest

from backend import services, voice_library
from backend.models import ProjectStatusEnum
from backend.store import ProjectStore

HOST = [1.0, 0.0, 0.0, 0.1]
GUEST = [0.0, 1.0, 0.0, 0.1]
OTHER = [0.0, 0.0, 1.0, 0.0]


@pytest.fixture
def lib(tmp_path, monkeypatch):
    monkeypatch.setattr(voice_library, "VOICE_LIBRARY_PATH", str(tmp_path / "voices.json"))
    return tmp_path


class TestLibrary:
    def test_enroll_and_summary(self, lib):
        voice_library.enroll("АЗК", HOST, "host")
        voice_library.enroll("АЗК", [0.9, 0.1, 0.0, 0.1], "host")  # второй образец
        voice_library.enroll("Батыршина Яна", GUEST)
        assert voice_library.summary() == [
            {"name": "АЗК", "role": "host", "samples": 2},
            {"name": "Батыршина Яна", "role": "guest", "samples": 1},
        ]

    def test_bad_input(self, lib):
        with pytest.raises(ValueError):
            voice_library.enroll("", HOST)
        with pytest.raises(ValueError):
            voice_library.enroll("X", HOST, "boss")

    def test_match_one_to_one_and_threshold(self, lib):
        voice_library.enroll("АЗК", HOST, "host")
        voice_library.enroll("Яна", GUEST)
        out = voice_library.match({"0": [0.95, 0.05, 0.0, 0.1], "1": OTHER, "2": GUEST})
        assert out["0"]["name"] == "АЗК" and out["0"]["role"] == "host"
        assert out["2"]["name"] == "Яна"
        assert "1" not in out  # ниже порога — не узнан

    def test_same_person_not_assigned_twice(self, lib):
        voice_library.enroll("АЗК", HOST, "host")
        out = voice_library.match({"0": HOST, "1": [0.97, 0.0, 0.0, 0.1]})
        assert len(out) == 1

    def test_remove_and_corrupted(self, lib):
        voice_library.enroll("Яна", GUEST)
        assert voice_library.remove("Яна") is True
        assert voice_library.remove("Яна") is False
        Path(voice_library.VOICE_LIBRARY_PATH).write_text("{битый", encoding="utf-8")
        assert voice_library.load() == []


def _seg(channel, text, start_ms, end_ms):
    return {"channel_tag": channel, "text": text,
            "words": [{"text": text, "start_ms": start_ms, "end_ms": end_ms}]}


class TestPipelineVoiceMatch:
    @pytest.fixture
    def store(self, tmp_path, monkeypatch, lib):
        st = ProjectStore(db_path=str(tmp_path / "v.db"))
        monkeypatch.setattr(services, "projects_db", st)
        monkeypatch.setattr(services, "TEMP_DIR", tmp_path)
        monkeypatch.setattr(services, "OUTPUT_DIR", tmp_path)
        monkeypatch.setattr(services, "SPEAKER_BOUNDARY_CORRECTION", False)
        return st

    def test_host_by_voice_overrides_heuristics(self, store):
        voice_library.enroll("АЗК", HOST, "host")
        voice_library.enroll("Ковальская Марина", GUEST)
        store.create("vp1", {"id": "vp1", "status": ProjectStatusEnum.TRANSCRIBING,
                             "created_at": 1.0,
                             # Голос "0" — гостья, "1" — ведущая (порядок «неудобный»).
                             "speaker_embeddings": {"0": GUEST, "1": HOST}})
        segs = [
            _seg("0", "Длинный рассказ гостьи о жизни и работе.", 0, 9000),
            _seg("1", "Правда?", 9000, 10000),
            _seg("0", "Да, и ещё много чего было интересного.", 10000, 18000),
        ]
        services._process_recognition_result("vp1", segs, "ф4_Ковальская Марина.wmv",
                                             Path("/nope.wmv"))
        speakers = store["vp1"]["result"]["speakers"]
        assert speakers["1"]["suggested_name"] == "АЗК"
        assert speakers["0"]["suggested_name"] == "Ковальская Марина"
        assert any("Узнаны по голосу" in w for w in store["vp1"]["result"]["warnings"])

    def test_no_embeddings_unchanged(self, store):
        voice_library.enroll("АЗК", HOST, "host")
        store.create("vp2", {"id": "vp2", "status": ProjectStatusEnum.TRANSCRIBING,
                             "created_at": 1.0})
        segs = [_seg("0", "Много текста тут.", 0, 10000), _seg("1", "Мало.", 10000, 11000)]
        services._process_recognition_result("vp2", segs, "Маданов_Антипенко.mp4",
                                             Path("/nope.wmv"))
        speakers = store["vp2"]["result"]["speakers"]
        assert speakers["0"]["suggested_name"] == "Маданов"

    def test_store_embeddings_normalizes_ids(self, store):
        store.create("vp3", {"id": "vp3", "status": ProjectStatusEnum.TRANSCRIBING,
                             "created_at": 1.0})
        services._store_speaker_embeddings("vp3", {"SPEAKER_00": HOST, "SPEAKER_01": GUEST})
        assert set(store["vp3"]["speaker_embeddings"]) == {"0", "1"}

    def test_participants_preassigned_by_voice(self):
        segs = [{"speaker": "0", "text": "Первый."}, {"speaker": "1", "text": "Второй."}]
        mapping = services._map_participants_to_voices(
            segs, ["Батыршина Яна", "Канаева Светлана"], None, ["0", "1"], {},
            preassigned={"0": "Канаева Светлана"},
        )
        assert mapping == {"0": "Канаева Светлана", "1": "Батыршина Яна"}


class TestVoiceApi:
    def test_enroll_endpoint(self, lib, tmp_path, monkeypatch):
        from fastapi.testclient import TestClient

        import backend.routes as routes
        from main import app
        st = ProjectStore(db_path=str(tmp_path / "api.db"))
        monkeypatch.setattr(routes, "projects_db", st)
        st.create("va1", {"id": "va1", "status": ProjectStatusEnum.COMPLETED,
                          "created_at": 1.0, "speaker_embeddings": {"0": HOST}})
        client = TestClient(app)
        r = client.post("/api/v1/projects/va1/voices",
                        json={"speaker_id": "0", "name": "АЗК", "role": "host"})
        assert r.status_code == 200, r.text
        assert client.get("/api/v1/voices").json() == [
            {"name": "АЗК", "role": "host", "samples": 1}]
        r = client.post("/api/v1/projects/va1/voices",
                        json={"speaker_id": "9", "name": "X", "role": "guest"})
        assert r.status_code == 400
        assert client.delete("/api/v1/voices/АЗК").status_code == 200
