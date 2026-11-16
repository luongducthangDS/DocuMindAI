"""Ba nhãn mới (false_premise / version_compare / eligibility): cue, route, khuôn trả lời."""

from __future__ import annotations

import pytest

from src.agent.intents import cue_intent


@pytest.mark.parametrize("query, expected", [
    ("Công ty được phạt tiền người lao động đi làm muộn tối đa bao nhiêu mỗi lần?", "false_premise"),
    ("Theo Bộ luật Lao động, người lao động phải làm đủ 24 tháng mới được nghỉ hằng năm?", "false_premise"),
    ("Số năm đóng để hưởng lương hưu theo luật 2024 thay đổi thế nào so với Luật 2014?", "version_compare"),
    ("Tôi đã đủ tuổi nghỉ hưu và đã đóng bảo hiểm xã hội 19 năm 11 tháng, có được hưởng lương hưu không?",
     "eligibility"),
])
def test_cue_recognises_the_hard_set(query, expected):
    assert cue_intent(query) == expected


@pytest.mark.parametrize("query", [
    "Mức lương tối thiểu vùng II hiện nay là bao nhiêu?",
    "Lương tối thiểu vùng 1 năm 2025 là bao nhiêu một giờ?",
    "Lao động nữ nghỉ hưu năm 2030 thì bao nhiêu tuổi?",
    # "trong năm nay" là mốc thời gian hợp lệ (lookup dùng năm của ngày tra cứu).
    "Lao động nam đã đóng bảo hiểm xã hội 16 năm. Nếu nghỉ việc trong năm nay thì phải đủ "
    "bao nhiêu tuổi mới được nghỉ hưu?",
])
def test_cue_recognises_table_lookups(query):
    assert cue_intent(query) == "table_lookup"


@pytest.mark.parametrize("query", [
    "Tôi làm 10 năm, đóng BHTN 5 năm, lương bình quân 12 triệu, nghỉ việc được trợ cấp thôi việc bao nhiêu?",
    "Lương chính thức 10 triệu thì lương thử việc tối thiểu là bao nhiêu?",
])
def test_cue_recognises_calculations(query):
    assert cue_intent(query) == "calculate"


@pytest.mark.parametrize("query", [
    "So sánh Luật BHXH 2014 và 2024",
    "Công ty cho nhân viên làm thêm 250 giờ/năm có đúng luật không?",
    "Người lao động được nghỉ hằng năm bao nhiêu ngày làm việc?",
    "Trợ cấp hằng tháng điều chỉnh thế nào?",
    # Điều kiện CHUNG cho người lao động, không phải quyền lợi của chính người hỏi.
    "Người lao động phải đóng bảo hiểm xã hội bắt buộc đủ 20 năm mới đủ điều kiện hưởng lương hưu?",
    # "Thay đổi điều kiện làm việc" là nghĩa vụ thông báo của NSDLĐ, không phải so phiên bản.
    "Công ty thay đổi điều kiện làm việc có phải thông báo trước không?",
    # Hai vùng trong một câu là câu so sánh — một ô của bảng không trả lời đủ.
    "So sánh lương tối thiểu vùng I và vùng II",
    # Không có vùng cụ thể thì không phải tra một ô.
    "Mức lương tối thiểu là bao nhiêu?",
    # calculate cần SỐ TIỀN cụ thể — đo gold 2026-11-16: cổng "có chữ số" cũ bắt 16 câu, 13 sai.
    # Câu hỏi thời hạn/điều kiện/thời gian hưởng chỉ có số năm, số tháng, %.
    "Người đang hưởng trợ cấp thất nghiệp bị tạm dừng hưởng trong trường hợp nào?",
    "Người lao động đã làm việc thường xuyên từ 12 tháng trở lên, khi chấm dứt hợp đồng lao động "
    "đúng luật thì mỗi năm làm việc được trợ cấp thôi việc bằng bao nhiêu tháng tiền lương?",
    "Người tham gia bảo hiểm thất nghiệp được hưởng những chế độ nào theo Luật Việc làm 2025?",
    "Theo Luật Việc làm 2025, người lao động phải đóng bảo hiểm thất nghiệp trong khoảng thời "
    "gian bao lâu để đủ điều kiện hưởng trợ cấp thất nghiệp?",
    # tuổi hưu sớm/muộn là ô bảng không có — RAG trả lời, không chèn tuổi thường.
    "Người lao động có trình độ chuyên môn, kỹ thuật cao được nghỉ hưu ở tuổi cao hơn tuổi "
    "nghỉ hưu trong điều kiện lao động bình thường tối đa bao nhiêu tuổi?",
])
def test_cue_does_not_steal_existing_intents(query):
    assert cue_intent(query) is None


def test_router_uses_cue_without_calling_llm(monkeypatch):
    from src.agent import graph
    from src.rag import generator

    def boom(*_a, **_k):
        raise AssertionError("cue tất định phải bỏ qua router LLM")

    monkeypatch.setattr(generator, "gemini_generate", boom)
    out = graph.router_node({
        "query": "Công ty được phạt tiền người lao động đi làm muộn tối đa bao nhiêu mỗi lần?",
        "steps": [],
    })
    assert (out["intent"], out["route_source"]) == ("false_premise", "cue")


def test_new_intents_run_the_normal_retrieval_pipeline():
    from src.agent.graph import route_by_intent

    for intent in ("false_premise", "version_compare", "eligibility", "table_lookup", "calculate"):
        assert route_by_intent({"intent": intent}) == "do_retrieve"


def test_answer_mode_reaches_the_prompt_and_forces_analysis(monkeypatch):
    from src.rag import generator
    from src.rag.retriever import RetrievedChunk

    seen = {}

    def fake_call(prompt, context, **_kw):
        seen["context"] = context
        return "Đáp án [1]"

    def fake_analysis(query, context, force=False):
        seen["force"] = force
        return ""

    monkeypatch.setattr(generator, "_call_gemini", fake_call)
    monkeypatch.setattr(generator, "_analysis_block", fake_analysis)
    chunks = [RetrievedChunk(text="Điều 1. Nội dung", score=0.9,
                              metadata={"dieu_header": "Điều 1", "title": "Luật"})]

    generator.generate_answer("Tôi có được hưởng không?", chunks, answer_mode="eligibility")
    assert "Xét điều kiện hưởng" in seen["context"]
    assert seen["force"] is True

    generator.generate_answer("Tiền lương là gì?", chunks)
    assert "Xét điều kiện hưởng" not in seen["context"]
    assert seen["force"] is False
