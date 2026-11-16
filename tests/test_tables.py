"""Registry bảng có cấu trúc: parse từ đúng văn bản, hiệu lực theo ngày, không đọc trí nhớ."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.rag import tables

CORPUS = Path("data/raw/lao_dong")
MANIFEST = Path("docs/corpus/corpus_manifest.yaml")


@pytest.fixture(scope="module")
def docs() -> list[tuple[str, list]]:
    from scripts.ingest_documents import build_clause_chunks
    from src.ingestion.manifest import load_manifest

    manifest = load_manifest(MANIFEST)
    return [(doc_id, build_clause_chunks(manifest[doc_id], CORPUS, "2026-11-16"))
            for doc_id in ("74-2024-ND-CP", "293-2025-ND-CP", "135-2020-ND-CP")]


@pytest.fixture(scope="module")
def registry(docs) -> dict:
    return tables.build(docs)


def _table(registry: dict, doc_id: str, table_id: str) -> dict:
    return next(t for t in registry["tables"] if t["doc_id"] == doc_id and t["table_id"] == table_id)


class TestParsing:
    def test_three_versions_are_parsed(self, registry):
        got = {(t["table_id"], t["doc_id"]) for t in registry["tables"]}
        assert got == {
            ("muc_luong_toi_thieu", "74-2024-ND-CP"),
            ("muc_luong_toi_thieu", "293-2025-ND-CP"),
            ("tuoi_nghi_huu", "135-2020-ND-CP"),
        }

    def test_wage_rows_match_the_decree_text(self, registry):
        import re

        for doc_id, expected in {
            "74-2024-ND-CP": {"I": (4_960_000, 23_800), "II": (4_410_000, 21_200),
                              "III": (3_860_000, 18_600), "IV": (3_450_000, 16_600)},
            "293-2025-ND-CP": {"I": (5_310_000, 25_500), "II": (4_730_000, 22_700),
                               "III": (4_140_000, 20_000), "IV": (3_700_000, 17_800)},
        }.items():
            table = _table(registry, doc_id, "muc_luong_toi_thieu")
            rows = {r["vung"]: (r["thang_dong"], r["gio_dong"]) for r in table["rows"]}
            assert rows == expected
            # Mọi số trong bảng phải xuất hiện nguyên văn ở đoạn nguồn.
            for monthly, hourly in rows.values():
                assert f"{monthly:,}".replace(",", ".") in table["source_snippet"]
                assert f"{hourly:,}".replace(",", ".") in table["source_snippet"]

    def test_retirement_schedule_covers_both_genders(self, registry):
        table = _table(registry, "135-2020-ND-CP", "tuoi_nghi_huu")
        nam = [r for r in table["rows"] if r["gioi_tinh"] == "nam"]
        nu = [r for r in table["rows"] if r["gioi_tinh"] == "nữ"]
        assert len(nam) == 8 and len(nu) == 15           # 7 năm + mốc "từ năm 2028 trở đi"
        assert nam[0] == {"gioi_tinh": "nam", "nam": 2021, "tuoi": 60, "thang": 3}
        assert {"gioi_tinh": "nam", "tu_nam": 2028, "tuoi": 62, "thang": 0} in nam
        assert {"gioi_tinh": "nữ", "tu_nam": 2035, "tuoi": 60, "thang": 0} in nu


class TestLookup:
    def test_wage_switches_exactly_on_the_effective_date(self):
        q = "Doanh nghiệp ở vùng II phải trả mức lương tối thiểu tháng là bao nhiêu?"
        before = tables.lookup(tables.parse_query(q), "2025-12-31")
        after = tables.lookup(tables.parse_query(q), "2026-01-01")
        assert before["rows"][0]["thang_dong"] == 4_410_000
        assert before["table"]["so_hieu"] == "74/2024/NĐ-CP"
        assert after["rows"][0]["thang_dong"] == 4_730_000
        assert after["table"]["so_hieu"] == "293/2025/NĐ-CP"

    def test_wage_before_coverage_returns_none(self):
        parsed = tables.parse_query("Mức lương tối thiểu vùng I là bao nhiêu?")
        assert tables.lookup(parsed, "2024-06-30") is None

    @pytest.mark.parametrize("gender, year, age, months", [
        ("nam", 2025, 61, 3),
        ("nữ", 2026, 57, 0),
        ("nam", 2030, 62, 0),      # mốc "từ năm 2028 trở đi"
        ("nữ", 2036, 60, 0),       # mốc "từ năm 2035 trở đi"
    ])
    def test_retirement_age_by_gender_and_year(self, gender, year, age, months):
        parsed = {"table_id": "tuoi_nghi_huu", "gioi_tinh": gender, "nam": year}
        row = tables.lookup(parsed, "2026-11-16")["rows"][0]
        assert (row["tuoi"], row["thang"]) == (age, months)

    def test_retirement_table_not_in_force_before_2021(self):
        parsed = {"table_id": "tuoi_nghi_huu", "gioi_tinh": "nam", "nam": 2020}
        assert tables.lookup(parsed, "2020-12-31") is None


class TestQueryParsing:
    def test_region_is_required_for_wage(self):
        assert tables.parse_query("Mức lương tối thiểu là bao nhiêu?") is None

    def test_digit_region_is_normalised(self):
        assert tables.parse_query("Lương tối thiểu vùng 3?")["vung"] == "III"

    def test_viet_nam_is_not_gender_nam(self):
        parsed = tables.parse_query("Tuổi nghỉ hưu ở Việt Nam năm 2026 là bao nhiêu?")
        assert parsed["gioi_tinh"] is None

    def test_both_genders_requests_both(self):
        parsed = tables.parse_query("Tuổi nghỉ hưu của lao động nam và nữ năm 2026?")
        assert parsed["gioi_tinh"] is None
        assert parsed["nam"] == 2026

    def test_now_is_enough_time_reference(self):
        # "trong năm nay" → nam=None, lookup lấy năm của ngày tra cứu.
        parsed = tables.parse_query(
            "Lao động nam đã đóng bảo hiểm xã hội 16 năm. Nếu nghỉ việc trong năm nay "
            "thì phải đủ bao nhiêu tuổi mới được nghỉ hưu?")
        assert parsed and parsed["gioi_tinh"] == "nam" and parsed["nam"] is None

    @pytest.mark.parametrize("query", [
        # Bảng chỉ có dòng điều kiện bình thường; nghỉ hưu sớm do nặng nhọc là ô khác.
        "Năm 2026, lao động nữ có đủ 15 năm làm nghề nặng nhọc, độc hại, nguy hiểm được nghỉ "
        "hưu sớm nhất ở độ tuổi nào?",
        # Nghỉ hưu muộn hơn cho người có chuyên môn, kỹ thuật cao — cũng không có trong bảng.
        "Người lao động có trình độ chuyên môn, kỹ thuật cao được nghỉ hưu ở tuổi cao hơn tuổi "
        "nghỉ hưu trong điều kiện lao động bình thường tối đa bao nhiêu tuổi?",
        # Không hỏi tuổi hưu: câu về điều chỉnh trợ cấp hằng tháng. "2024" là năm văn bản.
        "Người đủ tuổi nghỉ hưu nhưng chưa đủ thời gian đóng để hưởng lương hưu, đang hưởng "
        "trợ cấp hằng tháng theo Luật Bảo hiểm xã hội 2024, có được điều chỉnh mức trợ cấp không?",
        # Hỏi tuổi hưu nhưng không nêu năm/giới: "người lao động" chung thì không có một ô.
        "Người lao động đủ tuổi nghỉ hưu nhưng chưa đủ 15 năm đóng bảo hiểm xã hội thì có thể "
        "lựa chọn hưởng chế độ gì, và cần đáp ứng điều kiện gì?",
    ])
    def test_questions_the_table_cannot_answer_are_left_to_rag(self, query):
        assert tables.parse_query(query) is None
        assert tables.block_for(query, "2026-11-16") == ""

    def test_render_quotes_citation_and_validity(self):
        text = tables.block_for("Mức lương tối thiểu giờ của vùng III là bao nhiêu?", "2026-02-01")
        assert "293/2025/NĐ-CP" in text and "Điều 3" in text
        assert "20.000 đồng/giờ" in text and "01/01/2026" in text

    def test_explicit_year_pins_the_version_covering_that_year(self):
        parsed = tables.parse_query("Mức lương tối thiểu vùng I năm 2025 là bao nhiêu?")
        assert parsed["nam"] == 2025
        found = tables.lookup(parsed, "2026-11-16")      # đang tra năm 2026, hỏi năm 2025
        assert found["table"]["so_hieu"] == "74/2024/NĐ-CP"
        assert found["rows"][0]["thang_dong"] == 4_960_000

    def test_year_split_by_a_change_is_not_answered(self):
        # 74/2024 chỉ hiệu lực từ 01/07/2024 — không phiên bản nào phủ trọn năm ⇒ bỏ, không đoán.
        parsed = tables.parse_query("Lương tối thiểu vùng I năm 2024 là bao nhiêu?")
        assert tables.lookup(parsed, "2026-11-16") is None

    def test_two_regions_is_a_comparison_not_a_cell(self):
        assert tables.parse_query("So sánh lương tối thiểu vùng I và vùng II") is None

    def test_document_number_wins_over_the_registry(self):
        assert tables.block_for(
            "Mức lương tối thiểu vùng I theo Nghị định 74/2024 là bao nhiêu?", "2026-11-16") == ""

    def test_dates_are_not_mistaken_for_document_numbers(self):
        # "1/7/2025" chứa "7/2025" — lookbehind loại, khối vẫn được chèn.
        text = tables.block_for("Lương tối thiểu vùng I từ ngày 1/7/2025 là bao nhiêu?", "2026-11-16")
        assert "74/2024/NĐ-CP" in text


class TestPromptBlock:
    def test_verified_block_and_directive_reach_the_prompt(self, monkeypatch):
        from src.rag import generator
        from src.rag.retriever import RetrievedChunk

        seen = {}

        def fake_call(prompt, context, **_kw):
            seen["context"] = context
            return "Vùng II: 4.730.000 đồng/tháng [1]"

        monkeypatch.setattr(generator, "_call_gemini", fake_call)
        monkeypatch.setattr(generator, "_analysis_block", lambda *a, **k: "")
        chunks = [RetrievedChunk(text="Điều 3. Mức lương tối thiểu…", score=0.9,
                                 metadata={"dieu_header": "Điều 3", "title": "NĐ 293/2025"})]

        generator.generate_answer("Mức lương tối thiểu vùng II là bao nhiêu?", chunks,
                                  as_of_date="2026-06-01", answer_mode="table_lookup")
        assert "Bảng đã xác minh" in seen["context"]
        assert "4.730.000 đồng/tháng" in seen["context"]
        assert "Tra bảng đã xác minh" in seen["context"]

    def test_no_block_means_no_table_directive(self, monkeypatch):
        from src.rag import generator
        from src.rag.retriever import RetrievedChunk

        seen = {}

        def fake_call(prompt, context, **_kw):
            seen["context"] = context
            return "Theo NĐ 74/2024, vùng I là 4.960.000 đồng/tháng [1]"

        monkeypatch.setattr(generator, "_call_gemini", fake_call)
        monkeypatch.setattr(generator, "_analysis_block", lambda *a, **k: "")
        chunks = [RetrievedChunk(text="Điều 3. …", score=0.9, metadata={"dieu_header": "Điều 3"})]

        generator.generate_answer("Mức lương tối thiểu vùng I theo NĐ 74/2024 là bao nhiêu?", chunks,
                                  as_of_date="2026-11-16", answer_mode="table_lookup")
        assert "Tra bảng đã xác minh" not in seen["context"]


def test_committed_registry_matches_the_corpus(registry):
    """data/tables/tables.json là build artifact — lệch corpus là CI phải đỏ."""
    committed = json.loads(tables.TABLES_PATH.read_text(encoding="utf-8"))
    assert committed == registry
