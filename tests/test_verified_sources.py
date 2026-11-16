"""Khối bảng/phép tính đã xác minh phải để lại nguồn bấm được.

Đo app local 2026-11-16: câu "Mức lương tối thiểu vùng II" ra đúng 4.730.000 đồng nhưng
sources=[] — số lấy từ registry, Gemini không trích [N] nào (có lượt chép nguyên tiêu đề
khối vào ngoặc: "[Bảng đã xác minh (nguồn: 293/2025/NĐ-CP, …)]"). Hai lần siết prompt
không chặn được ở temperature 0, nên sửa bằng code: ngoặc chép tiêu đề → [N], và thẻ nguồn
tất định từ registry.
"""

from __future__ import annotations

import asyncio

from src.rag.generator import (
    _merge_verified,
    _record_verified_sources,
    _rewrite_verified_brackets,
    _rewrite_verified_stream,
    generate_answer,
    recorded_verified_sources,
    reset_verified_sources,
    start_verified_sources,
)
from src.rag.retriever import RetrievedChunk

WAGE_Q = "Mức lương tối thiểu vùng II là bao nhiêu?"
SEVERANCE_Q = ("Tôi làm việc 10 năm, đã đóng bảo hiểm thất nghiệp 5 năm, lương bình quân "
               "12 triệu đồng/tháng. Nghỉ việc đúng luật được trợ cấp thôi việc bao nhiêu?")


def _chunk(so_hieu: str) -> RetrievedChunk:
    return RetrievedChunk(
        text="nội dung",
        score=0.9,
        metadata={"title": f"Văn bản {so_hieu}", "dieu_header": "Điều 3",
                  "so_hieu": so_hieu, "source_url": ""},
    )


class TestBracketRewrite:
    def test_echoed_block_header_becomes_chunk_citation(self):
        answer = ("Mức lương tối thiểu vùng II là 4.730.000 đồng/tháng "
                  "[Bảng đã xác minh (nguồn: 293/2025/NĐ-CP, Điều 3 khoản 1, "
                  "hiệu lực 01/01/2026)].")
        out = _rewrite_verified_brackets(
            answer, [_chunk("11/2025/TT-BNV"), _chunk("293/2025/NĐ-CP")])
        assert out == "Mức lương tối thiểu vùng II là 4.730.000 đồng/tháng [2]."

    def test_echo_without_matching_chunk_keeps_words_drops_brackets(self):
        answer = "Mức lương là 4.730.000 đồng [Bảng đã xác minh (nguồn: 293/2025/NĐ-CP)]."
        out = _rewrite_verified_brackets(answer, [_chunk("45/2019/QH14")])
        assert out == "Mức lương là 4.730.000 đồng Bảng đã xác minh (nguồn: 293/2025/NĐ-CP)."

    def test_numeric_and_unrelated_brackets_untouched(self):
        answer = "Theo [1] và [Khoản 2] thì đúng."
        assert _rewrite_verified_brackets(answer, [_chunk("293/2025/NĐ-CP")]) == answer

    def test_stream_rewrite_handles_bracket_split_across_tokens(self):
        async def tokens():
            for piece in ("Lương là 4.730.000 ", "[Bảng đã xác",
                          " minh (nguồn: 293/2025/NĐ-CP)]."):
                yield piece

        async def collect():
            return "".join([t async for t in _rewrite_verified_stream(
                tokens(), [_chunk("293/2025/NĐ-CP")])])

        assert asyncio.run(collect()) == "Lương là 4.730.000 [1]."


class TestVerifiedSourceCard:
    def test_table_block_gives_a_source_when_model_cites_nothing(self, monkeypatch):
        from src.rag import generator

        monkeypatch.setattr(generator, "_call_gemini",
                            lambda *a, **k: "Vùng II là 4.730.000 đồng/tháng.")
        monkeypatch.setattr(generator, "_analysis_block", lambda *a, **k: "")

        out = generate_answer(WAGE_Q, [_chunk("45/2019/QH14")],
                              as_of_date="2026-11-16", answer_mode="table_lookup")
        verified = [s for s in out["sources"] if s.get("verified")]
        assert len(verified) == 1
        assert verified[0]["title"] == "Mức lương tối thiểu theo vùng"
        assert verified[0]["dieu_header"] == "Điều 3 khoản 1"
        assert verified[0]["so_hieu"] == "293/2025/NĐ-CP"
        assert verified[0]["index"] < 0  # không [N] nào trỏ tới thẻ này

    def test_table_source_is_not_repeated_when_the_document_is_cited(self, monkeypatch):
        from src.rag import generator

        monkeypatch.setattr(generator, "_call_gemini", lambda *a, **k: "Vùng II là 4.730.000 đồng [1].")
        monkeypatch.setattr(generator, "_analysis_block", lambda *a, **k: "")

        out = generate_answer(WAGE_Q, [_chunk("293/2025/NĐ-CP")],
                              as_of_date="2026-11-16", answer_mode="table_lookup")
        assert [s["index"] for s in out["sources"]] == [1]
        assert not any(s.get("verified") for s in out["sources"])

    def test_calc_block_gets_its_own_source(self, monkeypatch):
        from src.rag import generator

        monkeypatch.setattr(generator, "_call_gemini", lambda *a, **k: "Trợ cấp là 30.000.000 đồng.")
        monkeypatch.setattr(generator, "_analysis_block", lambda *a, **k: "")
        monkeypatch.setattr(generator, "gemini_generate", lambda *a, **k: (
            '{"facts": {"thang_lam_viec": 120, "thang_dong_bhtn": 60, '
            '"luong_binh_quan": 12000000}, "vung": null}'))

        out = generate_answer(SEVERANCE_Q, [_chunk("74/2025/QH15")], as_of_date="2026-11-16",
                              answer_mode="calculate")
        verified = [s for s in out["sources"] if s.get("verified")]
        assert [s["title"] for s in verified] == ["Trợ cấp thôi việc"]
        assert "45/2019/QH14" in verified[0]["dieu_header"]

    def test_merge_skips_verified_document_already_cited(self):
        cited = [{"index": 1, "title": "BLLĐ", "so_hieu": "45/2019/QH14"}]
        extra = [{"index": 0, "title": "Trợ cấp thôi việc", "doc_ids": ["45-2019-QH14"],
                  "verified": True}]
        assert _merge_verified(cited, extra) == cited


class TestRecordedVerifiedSources:
    def test_recorded_per_turn_and_cleared_on_reset(self):
        token = start_verified_sources()
        try:
            _record_verified_sources([{"index": 0, "title": "Mức lương tối thiểu theo vùng"}])
            assert [s["title"] for s in recorded_verified_sources()] == [
                "Mức lương tối thiểu theo vùng"]
        finally:
            reset_verified_sources(token)
        assert recorded_verified_sources() == []

    def test_record_outside_a_turn_is_a_noop(self):
        _record_verified_sources([{"index": 0, "title": "x"}])
        assert recorded_verified_sources() == []
