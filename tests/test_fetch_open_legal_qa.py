from scripts.fetch_open_legal_qa import build_candidates, is_labor


def test_is_labor():
    assert is_labor("Điều kiện hưởng trợ cấp thất nghiệp?")
    assert not is_labor("Mức phạt khi nhập khẩu phế liệu?")


def test_build_candidates_splits_by_topic():
    dang = [{"instruction": "Quyền nghỉ phép hằng năm?", "output": "12 ngày"},
            {"instruction": "Thừa kế đất đai?", "output": "x"}]
    nam = [{"question": "Phạt khi giả mạo nhãn sinh thái?", "ground_truth_context": ["a"]},
           {"question": "Ai quyết định thù lao Kiểm soát viên?", "ground_truth_context": ["tiền lương và thù lao"]}]
    c = build_candidates(dang, nam)
    assert [x["question"] for x in c["answer"]] == ["Quyền nghỉ phép hằng năm?"]
    assert [x["expected_behavior"] for x in c["out_of_scope"]] == ["out_of_scope"]
    assert len(c["out_of_scope"]) == 1  # câu nhắc tiền lương trong ngữ cảnh bị loại vì mơ hồ
