"""Phép tính trợ cấp: công thức đúng nguyên văn, làm tròn tháng lẻ, trần theo vùng, phiên bản luật."""

from __future__ import annotations

import pytest

from src.rag import calculator

MANIFEST = "docs/corpus/corpus_manifest.yaml"


@pytest.fixture
def facts(monkeypatch):
    """Thay bước LLM trích dữ kiện bằng dữ kiện có sẵn — mọi con số còn lại do engine tính."""
    def use(data: dict, vung: str | None = None):
        monkeypatch.setattr(calculator, "_extract", lambda q, need: (data, vung))
    return use


class TestDetection:
    @pytest.mark.parametrize("query, expected", [
        ("Làm 10 năm, đóng BHTN 5 năm, lương bình quân 12 triệu, nghỉ việc được trợ cấp thôi việc bao nhiêu?",
         ["tro_cap_thoi_viec"]),
        ("Bị mất việc sau 8 năm làm việc, lương 15 triệu, trợ cấp mất việc làm được bao nhiêu?",
         ["tro_cap_mat_viec"]),
        ("Đóng bảo hiểm thất nghiệp 48 tháng, lương bình quân 10 triệu, mức hưởng trợ cấp thất nghiệp?",
         ["tro_cap_that_nghiep"]),
        ("Lương chính thức 10 triệu thì lương thử việc tối thiểu là bao nhiêu?", ["luong_thu_viec"]),
    ])
    def test_detects_the_right_formula(self, query, expected):
        assert calculator.detect(query) == expected

    def test_sa_thai_is_not_severance(self):
        # Khoản 8 Điều 34 không nằm trong danh sách Điều 46 — không tính trợ cấp thôi việc.
        assert calculator.detect("Tôi bị sa thải sau 5 năm, trợ cấp thôi việc được bao nhiêu?") == []

    def test_contribution_rate_is_not_a_benefit_question(self):
        assert calculator.detect("Mức đóng bảo hiểm thất nghiệp là bao nhiêu phần trăm?") == []

    def test_formula_mentioned_but_no_digits_is_left_to_rag(self):
        from src.agent.intents import cue_intent

        assert calculator.detect("Cách tính trợ cấp thôi việc thế nào?") == ["tro_cap_thoi_viec"]
        assert cue_intent("Cách tính trợ cấp thôi việc thế nào?") is None


class TestCue:
    """Cue cho router nhanh: câu phải nêu SỐ TIỀN cụ thể, không chỉ "có chữ số"."""

    def test_money_plus_benefit_is_a_cue(self):
        assert calculator.cue(
            "Làm 10 năm, đóng BHTN 5 năm, lương bình quân 12 triệu, nghỉ việc được trợ cấp "
            "thôi việc bao nhiêu?") == ["tro_cap_thoi_viec"]

    @pytest.mark.parametrize("query", [
        # Đo gold 2026-11-16: cổng "có chữ số" bắt 16 câu calculate trong legal_qa_200, 13 sai.
        "Người đang hưởng trợ cấp thất nghiệp bị tạm dừng hưởng trong trường hợp nào?",
        "Theo Luật Việc làm 2025, người lao động phải đóng bảo hiểm thất nghiệp trong khoảng "
        "thời gian bao lâu để đủ điều kiện hưởng trợ cấp thất nghiệp?",
        "Người tham gia bảo hiểm thất nghiệp được hưởng những chế độ nào theo Luật Việc làm 2025?",
        "Cách tính trợ cấp thôi việc thế nào?",
    ])
    def test_no_money_means_no_cue(self, query):
        assert calculator.cue(query) == []

    def test_gate_lives_in_cue_not_detect(self):
        # Bước trích dữ kiện vẫn được phép chạy khi router LLM tự gắn nhãn calculate —
        # khi đó khối chỉ có công thức + dữ kiện thiếu, đúng thiết kế hỏi lại.
        q = "Người đang hưởng trợ cấp thất nghiệp bị tạm dừng hưởng trong trường hợp nào?"
        assert calculator.detect(q) == ["tro_cap_that_nghiep"]
        assert calculator.cue(q) == []


class TestSeverance:
    def test_half_month_per_year_after_subtracting_bhtn(self, facts):
        facts({"thang_lam_viec": 84, "thang_dong_bhtn": 48, "luong_binh_quan": 12_000_000})
        text = calculator.block_for("nghỉ việc, trợ cấp thôi việc bao nhiêu?", "2026-11-16")
        # 84 − 48 = 36 tháng = 3 năm → 0,5 × 12.000.000 × 3
        assert "**18.000.000 đồng**" in text
        assert "45/2019/QH14 Điều 46" in text and "145/2020/NĐ-CP" in text

    def test_odd_months_round_half_year_up_to_six(self, facts):
        facts({"thang_lam_viec": 60, "thang_dong_bhtn": 32, "luong_binh_quan": 12_000_000})
        # 28 tháng = 2 năm 4 tháng (≤ 6) → 2,5 năm → 15.000.000
        assert "**15.000.000 đồng**" in calculator.block_for(
            "nghỉ việc, trợ cấp thôi việc bao nhiêu?", "2026-11-16")

    def test_odd_months_over_six_round_one_year(self, facts):
        facts({"thang_lam_viec": 60, "thang_dong_bhtn": 25, "luong_binh_quan": 10_000_000})
        # 35 tháng = 2 năm 11 tháng (> 6) → 3 năm → 15.000.000
        assert "**15.000.000 đồng**" in calculator.block_for(
            "nghỉ việc, trợ cấp thôi việc bao nhiêu?", "2026-11-16")

    def test_all_service_covered_by_bhtn_means_zero(self, facts):
        facts({"thang_lam_viec": 60, "thang_dong_bhtn": 60, "luong_binh_quan": 10_000_000})
        text = calculator.block_for("nghỉ việc, trợ cấp thôi việc bao nhiêu?", "2026-11-16")
        assert "**0 đồng**" not in text
        assert "không còn thời gian tính trợ cấp" in text

    def test_under_twelve_months_is_not_eligible(self, facts):
        facts({"thang_lam_viec": 8, "thang_dong_bhtn": 8, "luong_binh_quan": 10_000_000})
        assert "KHÔNG đủ điều kiện" in calculator.block_for(
            "nghỉ việc, trợ cấp thôi việc bao nhiêu?", "2026-11-16")


class TestJobLoss:
    def test_one_month_per_year(self, facts):
        facts({"thang_lam_viec": 84, "thang_dong_bhtn": 48, "luong_binh_quan": 12_000_000})
        assert "**36.000.000 đồng**" in calculator.block_for(
            "bị mất việc, trợ cấp mất việc làm bao nhiêu?", "2026-11-16")

    def test_floor_of_two_months(self, facts):
        facts({"thang_lam_viec": 36, "thang_dong_bhtn": 24, "luong_binh_quan": 12_000_000})
        # 12 tháng → 1 năm < 2 ⇒ ít nhất 02 tháng lương
        text = calculator.block_for("bị mất việc, trợ cấp mất việc làm bao nhiêu?", "2026-11-16")
        assert "**24.000.000 đồng**" in text and "mức tối thiểu là 02 tháng" in text


class TestUnemployment:
    def test_sixty_percent_and_duration(self, facts):
        facts({"thang_dong_bhtn": 48, "luong_binh_quan_dong_bhtn": 10_000_000}, vung="II")
        text = calculator.block_for("đóng BHTN 48 tháng, trợ cấp thất nghiệp bao nhiêu?", "2026-11-16")
        # 60% × 10tr = 6tr; 48 tháng → 3 + 1 = 4 tháng; trần vùng II 5 × 4,73tr = 23,65tr
        assert "6.000.000 đồng/tháng" in text and "→ 4 tháng" in text
        assert "**24.000.000 đồng**" in text
        assert "Luật Việc làm 74/2025/QH15" in text

    def test_cap_five_times_minimum_wage(self, facts):
        facts({"thang_dong_bhtn": 24, "luong_binh_quan_dong_bhtn": 50_000_000}, vung="I")
        text = calculator.block_for("trợ cấp thất nghiệp bao nhiêu tiền?", "2026-11-16")
        # trần vùng I 2026 = 5 × 5.310.000 = 26.550.000 < 60% × 50tr
        assert "26.550.000" in text and "vượt trần" in text
        assert "**79.650.000 đồng**" in text  # 26.550.000 × 3

    def test_old_law_before_2026(self, facts):
        facts({"thang_dong_bhtn": 24, "luong_binh_quan_dong_bhtn": 45_000_000}, vung="I")
        text = calculator.block_for("trợ cấp thất nghiệp bao nhiêu tiền?", "2025-06-01")
        # Luật 38/2013; trần vùng I lúc đó = 5 × 4.960.000 = 24.800.000
        assert "38/2013/QH13" in text and "24.800.000" in text

    @pytest.mark.parametrize("months, duration", [(12, 3), (24, 3), (36, 3), (48, 4), (60, 5), (200, 12)])
    def test_duration_table(self, facts, months, duration):
        facts({"thang_dong_bhtn": months, "luong_binh_quan_dong_bhtn": 10_000_000}, vung="I")
        assert f"→ {duration} tháng" in calculator.block_for(
            "trợ cấp thất nghiệp bao nhiêu?", "2026-11-16")

    def test_under_twelve_months_is_not_eligible(self, facts):
        facts({"thang_dong_bhtn": 10, "luong_binh_quan_dong_bhtn": 10_000_000}, vung="I")
        assert "KHÔNG đủ điều kiện" in calculator.block_for(
            "trợ cấp thất nghiệp bao nhiêu?", "2026-11-16")

    def test_no_region_still_reports_the_cap_caveat(self, facts):
        facts({"thang_dong_bhtn": 24, "luong_binh_quan_dong_bhtn": 10_000_000}, vung=None)
        text = calculator.block_for("trợ cấp thất nghiệp bao nhiêu?", "2026-11-16")
        assert "Chưa đối chiếu được trần" in text


class TestProbation:
    def test_eighty_five_percent(self, facts):
        facts({"luong_cong_viec": 10_000_000})
        assert "**8.500.000 đồng/tháng**" in calculator.block_for(
            "lương thử việc tối thiểu là bao nhiêu?", "2026-11-16")


class TestMissingFactsAndValidation:
    def test_missing_facts_show_formula_and_ask(self, facts):
        facts({"thang_dong_bhtn": 48})
        text = calculator.block_for("nghỉ việc, trợ cấp thôi việc bao nhiêu?", "2026-11-16")
        assert "Công thức áp dụng" in text
        assert "Thiếu dữ kiện" in text and "tiền lương bình quân" in text
        assert "Thời gian làm việc thực tế" not in text      # không có phép tính nào được chạy

    def test_extract_failure_fails_open(self, monkeypatch):
        monkeypatch.setattr(calculator, "_extract", lambda q, need: None)
        assert calculator.block_for("nghỉ việc, trợ cấp thôi việc bao nhiêu?", "2026-11-16") == ""

    @pytest.mark.parametrize("payload, expected", [
        ('{"facts": {"luong_cong_viec": 12}}', {}),                 # 12 đồng: ngoài biên
        ('{"facts": {"luong_cong_viec": true}}', {}),               # bool không phải số
        ('{"facts": {"luong_cong_viec": "10000000"}}', {}),         # chuỗi: không nhận
        ('{"facts": {"luong_cong_viec": 10000000}}', {"luong_cong_viec": 10_000_000}),
    ])
    def test_clean_rejects_implausible_values(self, payload, expected):
        got, vung = calculator._clean(payload, ["luong_cong_viec"])
        assert got == expected and vung is None

    def test_clean_normalises_region(self):
        assert calculator._clean('{"facts": {}, "vung": "2"}', [])[1] == "II"


def test_llm_failure_marks_degraded(monkeypatch):
    from src.rag import generator
    from src.rag.context import degraded_flags, reset_degraded, start_degraded

    def boom(*_a, **_k):
        raise RuntimeError("429")

    monkeypatch.setattr(generator, "gemini_generate", boom)
    token = start_degraded()
    try:
        assert calculator.block_for("nghỉ việc, trợ cấp thôi việc bao nhiêu?", "2026-11-16") == ""
        assert "calculate_failed" in degraded_flags()
    finally:
        reset_degraded(token)


class TestPromptBlock:
    Q = "Làm 10 năm, đóng BHTN 5 năm, lương bình quân 12 triệu, nghỉ việc được trợ cấp thôi việc bao nhiêu?"

    def _context(self, monkeypatch, answer_mode: str | None) -> dict:
        from src.rag import generator
        from src.rag.retriever import RetrievedChunk

        seen = {}

        def fake_call(prompt, context, **_kw):
            seen["context"] = context
            return "Trợ cấp thôi việc là 18.000.000 đồng [1]"

        monkeypatch.setattr(generator, "_call_gemini", fake_call)
        monkeypatch.setattr(generator, "_analysis_block", lambda *a, **k: "")
        chunks = [RetrievedChunk(text="Điều 46. Trợ cấp thôi việc…", score=0.9,
                                 metadata={"dieu_header": "Điều 46"})]
        generator.generate_answer(self.Q, chunks, as_of_date="2026-11-16", answer_mode=answer_mode)
        return seen

    def test_verified_calculation_and_directive_reach_the_prompt(self, monkeypatch, facts):
        facts({"thang_lam_viec": 120, "thang_dong_bhtn": 60, "luong_binh_quan": 12_000_000})
        context = self._context(monkeypatch, "calculate")["context"]
        # 120 tháng − 60 tháng BHTN = 60 tháng = 5 năm → 0,5 × 12.000.000 × 5
        assert "Phép tính đã xác minh" in context
        assert "**30.000.000 đồng**" in context
        assert "Phép tính đã xác minh (bắt buộc)" in context

    def test_no_block_means_no_calculate_directive(self, monkeypatch):
        # LLM trích dữ kiện hỏng ⇒ không có khối; nhãn phải bị bỏ chứ không dặn model dùng khối vắng mặt.
        monkeypatch.setattr(calculator, "_extract", lambda q, need: None)
        context = self._context(monkeypatch, "calculate")["context"]
        assert "Phép tính đã xác minh" not in context
        assert "Phép tính đã xác minh (bắt buộc)" not in context

    def test_calculation_block_costs_a_call_only_when_labelled(self, monkeypatch):
        """Ngân sách lời gọi: nhãn khác calculate không được chạm tới bước trích dữ kiện."""
        from src.rag import generator

        calls = []
        monkeypatch.setattr(generator, "_calc_block", lambda q, d: calls.append(q) or "")
        self._context(monkeypatch, None)
        assert calls == []
        self._context(monkeypatch, "table_lookup")
        assert calls == []
        self._context(monkeypatch, "calculate")
        assert len(calls) == 1


def test_every_formula_points_at_documents_in_the_corpus():
    from src.ingestion.manifest import load_manifest

    manifest = load_manifest(MANIFEST)
    for formula in calculator.FORMULAS:
        assert formula["refs"].strip()
        assert formula["effective_from"] < formula["effective_to"]
        assert set(formula["docs"]) <= set(manifest), formula["id"]
        assert formula["facts"] and set(formula["facts"]) <= set(calculator._FACTS)

    keys = [(f["id"], f["effective_from"]) for f in calculator.FORMULAS]
    assert len(keys) == len(set(keys))

    bhtn = sorted((f["effective_from"], f["effective_to"]) for f in calculator.FORMULAS
                  if f["id"] == "tro_cap_that_nghiep")
    assert bhtn == [("2015-01-01", "2026-01-01"), ("2026-01-01", calculator.OPEN)]
