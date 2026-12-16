"""Nhãn câu hỏi cần một KHUÔN trả lời khác, dùng chung cho REST (router LLM) và WebSocket.

WS không chạy router — nó luôn truy hồi rồi stream — nên các cue ở đây là đường tắt tất định
cho cả hai đường. Cue chỉ chọn khuôn trả lời; truy hồi vẫn đi pipeline thường.

Vì sao ba nhãn này:
  • false_premise — câu hỏi chứa tiền đề trái luật (phạt tiền NLĐ, phải làm đủ … mới được).
    Trả lời trôi chảy trong khuôn tiền đề sai là lỗi nặng nhất, nên phải đính chính trước.
  • version_compare — so sánh hai phiên bản của cùng một điều. `compare` hiện so hai VĂN BẢN,
    còn đường versions trong research lại phụ thuộc regex trên câu hỏi (đo được khớp 0/231 câu gold).
  • eligibility — quyền lợi của chính người hỏi: cần checklist điều kiện đạt/chưa đạt, khác với
    compliance_check (doanh nghiệp có đúng luật không, chấm định lượng).
  • table_lookup — hỏi đúng một ô của bảng số liệu (lương tối thiểu theo vùng, tuổi nghỉ hưu theo
    năm/giới): trả lời bằng bảng đã trích sẵn lúc ingest (src/rag/tables.py), không đọc văn xuôi.
  • calculate — bài toán có DỮ KIỆN của người hỏi (số năm, số tháng đóng, mức lương): LLM chỉ chép
    số, src/rag/calculator.py tính tất định và khối "Phép tính đã xác minh" vào prompt. Cue đòi
    câu hỏi nêu SỐ TIỀN cụ thể: câu "cách tính trợ cấp thôi việc thế nào" không có dữ kiện để tính,
    để RAG trả lời; cổng "có chữ số" cũ bắt cả câu hỏi tuổi hưu/danh mục chế độ (13/16 sai).
"""

from __future__ import annotations

import re

# Câu hỏi so sánh theo thời gian / thay đổi giữa hai phiên bản văn bản.
# Chuyển từ src/agent/research.py để router và research dùng chung một định nghĩa.
# "thay đổi điều kiện làm việc" là nghĩa vụ thông báo, KHÔNG phải so phiên bản — bỏ nhánh
# "điều kiện" (đo: 11/11 câu gold graphrag vẫn khớp nhờ "thay đổi thế nào/khác gì/có gì khác").
CHANGE_RE = re.compile(
    r"thay đổi (?:gì|thế nào|ra sao|như thế nào|những gì|so)|có gì (?:khác|mới)|khác (?:gì|thế nào) so|"
    r"so với (?:luật|quy định|nghị định|bộ luật|trước|mức|bản|văn bản)[^?]*?(?:cũ|trước|20\d\d)|trước đây|"
    r"(?:luật|quy định|bản|văn bản|mức) cũ|điểm mới|mới so với|sắp có hiệu lực|sửa đổi (?:gì|những|ra sao|thế nào)",
    re.IGNORECASE)

# Tiền đề có khả năng trái luật. Cố ý hẹp: chỉ chế tài dân sự với NLĐ (phạt/trừ/giữ lương,
# đuổi việc) và điều kiện "phải làm/đóng đủ … mới được". "Đơn phương chấm dứt" KHÔNG vào đây
# vì NSDLĐ được làm thật — route nhầm chỉ tốn thêm lượt phân tích, nhưng hẹp vẫn hơn.
FALSE_PREMISE_RE = re.compile(
    r"(?:công ty|doanh nghiệp|người sử dụng lao động|nsdlđ|chủ sử dụng)\b[^?]{0,40}?"
    r"\bđược\s+(?:phạt|trừ lương|giữ lương|đuổi việc|sa thải)\b"
    r"|\bphải\s+(?:làm|đóng)\s+đủ\b[^?]{0,40}?\bmới\s+được\b"
    # Khẳng định chờ xác nhận ở cuối câu ("..., đúng không?"): tiền đề có thể sai, cần đối chiếu điều luật.
    r"|,\s*(?:có\s+)?đúng\s+không\s*\??\s*$",
    re.IGNORECASE,
)

# Quyền lợi của chính người hỏi (checklist), khác phán quyết doanh nghiệp đúng/sai.
# Chỉ nhận đại từ ngôi thứ nhất: câu điều kiện CHUNG ("người lao động phải đóng bao lâu…") cũng
# chứa "được hưởng", nhưng khuôn Đạt/Chưa đạt theo dữ kiện cá nhân không áp được cho chúng.
ELIGIBILITY_RE = re.compile(
    r"\b(?:tôi|em|mình|cháu|anh|chị)\b[^?]{0,160}?"
    r"\b(?:có được hưởng|được hưởng|đủ điều kiện|hưởng (?:lương hưu|trợ cấp)|rút (?:bhxh|bảo hiểm xã hội))\b",
    re.IGNORECASE,
)

ANSWER_MODES = frozenset(
    {"false_premise", "version_compare", "eligibility", "table_lookup", "calculate"})


def cue_intent(query: str) -> str | None:
    """Nhãn từ cue tất định; None = không đủ chắc, để router LLM (REST) quyết."""
    q = query or ""
    if FALSE_PREMISE_RE.search(q):
        return "false_premise"
    # So sánh/thay đổi và checklist điều kiện đứng TRƯỚC table_lookup: câu "lương tối thiểu vùng I
    # thay đổi thế nào" cần hai vế phiên bản chứ không phải một con số; câu "tôi đủ tuổi, tuổi nghỉ
    # hưu của tôi là bao nhiêu" cần checklist. Câu lọt nhãn khác vẫn nhận khối bảng đã xác minh
    # (generator._table_block chèn theo parse_query, không theo nhãn).
    if CHANGE_RE.search(q):
        return "version_compare"
    if ELIGIBILITY_RE.search(q):
        return "eligibility"
    from src.rag.tables import parse_query  # import muộn: intents.py không kéo theo module RAG

    if parse_query(q):
        return "table_lookup"
    from src.rag.calculator import cue

    if cue(q):
        return "calculate"
    return None
