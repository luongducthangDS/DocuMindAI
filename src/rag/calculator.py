"""Công thức trợ cấp/tiền lương, tính TẤT ĐỊNH trên dữ kiện do LLM trích xuất.

LLM chỉ đọc câu hỏi và CHÉP LẠI con số người dùng đã nêu (JSON); mọi phép tính chạy ở đây
bằng Decimal. Lý do: đoán số là đường ngắn nhất tới "câu trả lời sai có thẩm quyền" — cùng
lý do đã gỡ đường "LLM trích số" của compliance (2026-10-18, đoán "10 tháng lương" thành
10 triệu).

Công thức + căn cứ điều luật viết tay từ corpus, có phiên bản theo `effective_from/to`:
  • trợ cấp thôi việc / mất việc làm — BLLĐ 45/2019 Điều 46, 47; NĐ 145/2020 Điều 8 khoản 2, 3
    (làm tròn tháng lẻ ≤ 6 → 1/2 năm, > 6 → 1 năm; mất việc ít nhất 02 tháng lương);
  • trợ cấp thất nghiệp — Luật Việc làm 74/2025 Điều 39 (từ 2026-01-01) và 38/2013 Điều 50
    (60%, trần 5 lần lương tối thiểu vùng, 3 tháng cho 12–36 tháng, +1 mỗi 12 tháng, tối đa 12);
  • tiền lương thử việc — BLLĐ Điều 26 (ít nhất 85%).
Không có registry JSON tách rời: công thức cần mã (làm tròn, trần theo vùng), tách dữ liệu
khỏi mã chỉ tạo chỗ lệch. tests/test_calculator.py đối chiếu từng con số với nguyên văn.

Thiếu dữ kiện ⇒ khối vẫn nêu công thức + đúng dữ kiện cần hỏi lại, KHÔNG bịa số. LLM hỏng ⇒
trả '' (fail open) + cờ degraded `calculate_failed`; câu trả lời rơi về RAG bình thường.
"""
from __future__ import annotations

import json
import re
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from loguru import logger

OPEN = "9999-12-31"

_MONEY_LO, _MONEY_HI = 100_000, 1_000_000_000
_MONTHS_LO, _MONTHS_HI = 0, 600

_REGION = {"I": "I", "II": "II", "III": "III", "IV": "IV", "1": "I", "2": "II", "3": "III", "4": "IV"}
_REGION_RE = re.compile(r"vùng\s*(IV|III|II|I|[1-4])\b", re.IGNORECASE)

# Nhãn cho bước trích dữ kiện (prompt) — đơn vị viết đúng thứ người dùng hay nói.
_FACTS = {
    "thang_lam_viec": ("tổng số tháng đã làm việc thực tế cho người sử dụng lao động (tính cả thời gian thử việc)", "tháng"),
    "thang_dong_bhtn": ("số tháng đã tham gia bảo hiểm thất nghiệp", "tháng"),
    "luong_binh_quan": ("tiền lương bình quân 6 tháng liền kề theo hợp đồng lao động trước khi thôi việc", "đồng/tháng"),
    "luong_binh_quan_dong_bhtn": ("tiền lương bình quân 6 tháng đã đóng bảo hiểm thất nghiệp gần nhất", "đồng/tháng"),
    "luong_cong_viec": ("mức lương của công việc làm căn cứ tính lương thử việc", "đồng/tháng"),
}
_BOUNDS = {"thang_lam_viec": (_MONTHS_LO, _MONTHS_HI), "thang_dong_bhtn": (_MONTHS_LO, _MONTHS_HI),
           "luong_binh_quan": (_MONEY_LO, _MONEY_HI), "luong_binh_quan_dong_bhtn": (_MONEY_LO, _MONEY_HI),
           "luong_cong_viec": (_MONEY_LO, _MONEY_HI)}


def _years(months: int) -> Decimal:
    """NĐ 145/2020 Điều 8 khoản 3 điểm c: đủ 12 tháng = 1 năm; lẻ ≤ 6 tháng = 1/2 năm, > 6 = 1 năm."""
    whole, rem = divmod(months, 12)
    return Decimal(whole) + (Decimal("0.5") if 1 <= rem <= 6 else Decimal(1) if rem > 6 else Decimal(0))


def _int(value) -> int:
    return int(Decimal(str(value)).to_integral_value(rounding=ROUND_HALF_UP))


def _money(value: int) -> str:
    return f"{int(value):,}".replace(",", ".")


def _num(value: Decimal) -> str:
    return str(int(value)) if value == value.to_integral_value() else str(value).replace(".", ",")


def _date(iso: str) -> str:
    parts = (iso or "").split("-")
    return f"{parts[2]}/{parts[1]}/{parts[0]}" if len(parts) == 3 else iso


# ── Công thức ──────────────────────────────────────────────────────────────────

def _severance(f: dict, ctx: dict) -> dict:
    worked, bhtn = _int(f["thang_lam_viec"]), _int(f["thang_dong_bhtn"])
    wage = _int(f["luong_binh_quan"])
    steps = [f"- Thời gian làm việc thực tế: {worked} tháng; đã tham gia BHTN: {bhtn} tháng."]
    if worked < 12:
        return {"steps": steps, "total": None,
                "note": f"làm việc {worked} tháng (< 12 tháng) nên KHÔNG đủ điều kiện hưởng trợ cấp thôi việc"}
    left = worked - bhtn
    if left <= 0:
        return {"steps": steps + [f"- Thời gian tính trợ cấp = {worked} − {bhtn} = {left} tháng."],
                "total": 0,
                "note": "toàn bộ thời gian làm việc đã tham gia bảo hiểm thất nghiệp nên không còn "
                        "thời gian tính trợ cấp thôi việc"}
    years = _years(left)
    total = int((Decimal(wage) * Decimal("0.5") * years).to_integral_value(rounding=ROUND_HALF_UP))
    steps += [
        f"- Thời gian tính trợ cấp = {worked} − {bhtn} = {left} tháng → {_num(years)} năm "
        "(lẻ ≤ 6 tháng = 1/2 năm, trên 6 tháng = 1 năm).",
        f"- Tiền lương bình quân 6 tháng liền kề: {_money(wage)} đồng/tháng.",
        f"- Trợ cấp = 1/2 × {_money(wage)} × {_num(years)} = **{_money(total)} đồng**.",
    ]
    return {"steps": steps, "total": total}


def _job_loss(f: dict, ctx: dict) -> dict:
    worked, bhtn = _int(f["thang_lam_viec"]), _int(f["thang_dong_bhtn"])
    wage = _int(f["luong_binh_quan"])
    steps = [f"- Thời gian làm việc thực tế: {worked} tháng; đã tham gia BHTN: {bhtn} tháng."]
    if worked < 12:
        return {"steps": steps, "total": None,
                "note": f"làm việc {worked} tháng (< 12 tháng) nên KHÔNG đủ điều kiện hưởng trợ cấp mất việc làm"}
    left = max(worked - bhtn, 0)
    years = _years(left)
    paid = max(years, Decimal(2))
    total = int((Decimal(wage) * paid).to_integral_value(rounding=ROUND_HALF_UP))
    steps += [
        f"- Thời gian tính trợ cấp = {worked} − {bhtn} = {left} tháng → {_num(years)} năm.",
        f"- Tiền lương bình quân 6 tháng liền kề: {_money(wage)} đồng/tháng.",
        f"- Trợ cấp = 1 tháng lương × {_num(paid)} tháng = **{_money(total)} đồng**.",
    ]
    note = ("thời gian tính trợ cấp dưới 24 tháng nên mức tối thiểu là 02 tháng tiền lương "
            "(NĐ 145/2020 Điều 8 khoản 2)") if paid > years else ""
    return {"steps": steps, "total": total, "note": note}


def _unemployment(f: dict, ctx: dict) -> dict:
    months, avg = _int(f["thang_dong_bhtn"]), _int(f["luong_binh_quan_dong_bhtn"])
    steps = [f"- Số tháng đã đóng BHTN: {months}; tiền lương bình quân 6 tháng đóng gần nhất: "
             f"{_money(avg)} đồng/tháng."]
    if months < 12:
        return {"steps": steps, "total": None,
                "note": f"đóng {months} tháng (< 12 tháng) nên KHÔNG đủ điều kiện hưởng trợ cấp thất nghiệp "
                        "(cần đóng đủ 12 tháng trong 24 tháng trước khi chấm dứt)"}
    duration = min(3 + max(0, (months - 36) // 12), 12)
    base = int((Decimal(avg) * Decimal("0.6")).to_integral_value(rounding=ROUND_HALF_UP))
    cap_month = 5 * ctx["min_wage"] if ctx.get("min_wage") else None
    monthly, note = base, ""
    line = f"- Mức hưởng = 60% × {_money(avg)} = {_money(base)} đồng/tháng."
    if cap_month:
        if base > cap_month:
            monthly = cap_month
            note = f"mức 60% vượt trần 5 lần lương tối thiểu tháng vùng {ctx.get('vung')} ({_money(cap_month)} đồng)"
        line += (f" Trần vùng {ctx.get('vung')} = 5 × {_money(ctx['min_wage'])} = {_money(cap_month)} đồng"
                 + (" → vượt trần, áp trần." if monthly == cap_month else " → không vượt trần."))
    else:
        line += (" Chưa đối chiếu được trần 5 lần lương tối thiểu tháng (câu hỏi không nêu vùng) — "
                 "mức 60% có thể cao hơn trần áp dụng.")
    steps += [
        line,
        f"- Thời gian hưởng: {months} tháng đóng → {duration} tháng (12–36 tháng được 3 tháng, sau đó cứ "
        "đủ 12 tháng thêm 1 tháng, tối đa 12 tháng).",
        f"- Tổng = {_money(monthly)} × {duration} = **{_money(monthly * duration)} đồng**.",
    ]
    return {"steps": steps, "total": monthly * duration, "note": note}


def _probation(f: dict, ctx: dict) -> dict:
    wage = _int(f["luong_cong_viec"])
    total = int((Decimal(wage) * Decimal("0.85")).to_integral_value(rounding=ROUND_HALF_UP))
    return {"steps": [
        f"- Mức lương của công việc: {_money(wage)} đồng/tháng.",
        f"- Tiền lương thử việc ít nhất = 85% × {_money(wage)} = **{_money(total)} đồng/tháng**.",
    ], "total": total}


FORMULAS: list[dict] = [
    {
        "id": "tro_cap_thoi_viec",
        "title": "Trợ cấp thôi việc",
        "docs": ["45-2019-QH14", "145-2020-ND-CP"],
        "refs": "BLLĐ 45/2019/QH14 Điều 46 khoản 1, 2, 3; NĐ 145/2020/NĐ-CP Điều 8 khoản 3",
        "effective_from": "2021-01-01",
        "effective_to": OPEN,
        "facts": ["thang_lam_viec", "thang_dong_bhtn", "luong_binh_quan"],
        "compute": _severance,
        "caveat": "chỉ áp dụng khi HĐLĐ chấm dứt theo khoản 1, 2, 3, 4, 6, 7, 9, 10 Điều 34 — "
                  "sa thải (khoản 8), tự ý bỏ việc (điểm e khoản 1 Điều 36), đủ điều kiện hưởng lương hưu "
                  "KHÔNG được hưởng",
    },
    {
        "id": "tro_cap_mat_viec",
        "title": "Trợ cấp mất việc làm",
        "docs": ["45-2019-QH14", "145-2020-ND-CP"],
        "refs": "BLLĐ 45/2019/QH14 Điều 47 khoản 1, 2, 3; NĐ 145/2020/NĐ-CP Điều 8 khoản 2, 3",
        "effective_from": "2021-01-01",
        "effective_to": OPEN,
        "facts": ["thang_lam_viec", "thang_dong_bhtn", "luong_binh_quan"],
        "compute": _job_loss,
        "caveat": "chỉ áp dụng khi người lao động mất việc làm theo khoản 11 Điều 34 (thay đổi cơ cấu, "
                  "công nghệ hoặc vì lý do kinh tế; chia, tách, hợp nhất, sáp nhập…)",
    },
    {
        "id": "tro_cap_that_nghiep",
        "title": "Trợ cấp thất nghiệp",
        "docs": ["74-2025-QH15"],
        "refs": "Luật Việc làm 74/2025/QH15 Điều 39 khoản 1, 2",
        "effective_from": "2026-01-01",
        "effective_to": OPEN,
        "facts": ["thang_dong_bhtn", "luong_binh_quan_dong_bhtn"],
        "compute": _unemployment,
    },
    {
        "id": "tro_cap_that_nghiep",
        "title": "Trợ cấp thất nghiệp",
        "docs": ["38-2013-QH13"],
        "refs": "Luật Việc làm 38/2013/QH13 Điều 50 khoản 1, 2",
        "effective_from": "2015-01-01",
        "effective_to": "2026-01-01",
        "facts": ["thang_dong_bhtn", "luong_binh_quan_dong_bhtn"],
        "compute": _unemployment,
    },
    {
        "id": "luong_thu_viec",
        "title": "Tiền lương thử việc",
        "docs": ["45-2019-QH14"],
        "refs": "BLLĐ 45/2019/QH14 Điều 26",
        "effective_from": "2021-01-01",
        "effective_to": OPEN,
        "facts": ["luong_cong_viec"],
        "compute": _probation,
    },
]

# ── Nhận dạng câu hỏi ──────────────────────────────────────────────────────────

_SEV_RE = re.compile(r"trợ cấp thôi việc", re.IGNORECASE)
_QUIT_RE = re.compile(r"nghỉ việc|thôi việc|chấm dứt hợp đồng", re.IGNORECASE)
_ASK_RE = re.compile(r"trợ cấp|bao nhiêu|tính|nhận|được hưởng", re.IGNORECASE)
_JOBLOSS_RE = re.compile(r"trợ cấp mất việc|mất việc làm", re.IGNORECASE)
_UNEMP_RE = re.compile(r"trợ cấp thất nghiệp", re.IGNORECASE)
_BHTN_RE = re.compile(r"bảo hiểm thất nghiệp|\bbhtn\b", re.IGNORECASE)
_BHTN_ASK_RE = re.compile(r"mức hưởng|được hưởng|hưởng bao nhiêu|bao nhiêu tháng|bao nhiêu tiền|nhận", re.IGNORECASE)
_CONTRIB_RE = re.compile(r"mức đóng|tỷ lệ đóng|đóng bao nhiêu|phần trăm|%", re.IGNORECASE)
_PROBATION_RE = re.compile(r"(?:tiền )?lương thử việc|(?:tiền )?lương trong thời gian thử việc", re.IGNORECASE)
_MONEY_RE = re.compile(r"\d[\d.,]*\s*(?:triệu|đồng|nghìn|tr\b|vnd|đ\b)", re.IGNORECASE)


def cue(query: str) -> list[str]:
    """detect() cho router nhanh, thêm cổng "câu hỏi phải nêu SỐ TIỀN cụ thể".

    Đo trên gold 2026-11-16: cổng cũ (chỉ cần có chữ số) bắt 16 câu calculate, 13 sai —
    câu hỏi tuổi hưu/danh mục chế độ cũng có số năm, % hoặc 20xx. Số tiền là dấu hiệu
    tình huống cụ thể đủ để bỏ một lời gọi trích dữ kiện; câu không nêu tiền thì RAG trả
    công thức (LLM router vẫn được quyền gắn nhãn calculate, khi đó khối chỉ có công thức
    + danh sách dữ kiện thiếu)."""
    if not _MONEY_RE.search(query or ""):
        return []
    return detect(query)


def detect(query: str) -> list[str]:
    """Câu hỏi cần tính khoản nào — tối đa 2, theo thứ tự ưu tiên hiển thị.

    "sa thải" không vào trợ cấp thôi việc: khoản 8 Điều 34 không nằm trong danh sách Điều 46.
    Câu hỏi mức ĐÓNG bảo hiểm thất nghiệp (%) không phải câu hỏi mức HƯỞNG — không nhận.
    """
    q = query or ""
    ids: list[str] = []
    if _JOBLOSS_RE.search(q) and _ASK_RE.search(q):
        ids.append("tro_cap_mat_viec")
    elif "sa thải" not in q.lower() and (_SEV_RE.search(q) or (_QUIT_RE.search(q) and _ASK_RE.search(q))):
        ids.append("tro_cap_thoi_viec")
    if (_UNEMP_RE.search(q) or (_BHTN_RE.search(q) and _BHTN_ASK_RE.search(q))) and not _CONTRIB_RE.search(q):
        ids.append("tro_cap_that_nghiep")
    if _PROBATION_RE.search(q):
        ids.append("luong_thu_viec")
    return ids[:2]


def _version(formula_id: str, as_of: str) -> dict | None:
    live = [f for f in FORMULAS
            if f["id"] == formula_id and f["effective_from"] <= as_of < f["effective_to"]]
    return max(live, key=lambda f: f["effective_from"]) if live else None


def sources(query: str, as_of: str) -> list[dict]:
    """Thẻ nguồn cho công thức đã chọn — tất định, KHÔNG gọi lại LLM trích dữ kiện.

    Căn cứ là `refs` viết tay trong FORMULAS (đã đối chiếu nguyên văn ở test_calculator);
    thẻ này đảm bảo câu trả lời có nguồn bấm được kể cả khi khối tính chỉ còn phần công
    thức (thiếu dữ kiện) và model không trích [N] nào.
    """
    as_of = as_of or date.today().isoformat()
    out: list[dict] = []
    for formula_id in detect(query or ""):
        formula = _version(formula_id, as_of)
        if not formula:
            continue
        out.append({
            "index": 0,
            "title": formula["title"],
            "dieu_header": formula["refs"],
            "doc_ids": list(formula["docs"]),
            "score": 1.0,
            "verified": True,
        })
    return out


# ── Trích dữ kiện bằng LLM (chỉ chép số, không tính) ──────────────────────────

_EXTRACT_PROMPT = """Trích xuất dữ kiện cho bài tính trợ cấp lao động từ câu hỏi dưới đây. \
KHÔNG tính toán, KHÔNG suy luận thêm — chỉ chép lại con số người dùng đã NÊU RÕ.

Câu hỏi: {query}

Dữ kiện cần:
{facts}
- vung: vùng lương tối thiểu nơi làm việc ("I", "II", "III", "IV") — chỉ khi câu hỏi nêu.

Quy đổi đơn vị: số tháng (năm → tháng: 3 năm = 36 tháng); tiền VND đầy đủ ("15 triệu" → 15000000, \
"8,5 triệu" → 8500000). Không có con số nào cho một dữ kiện thì BỎ dữ kiện đó khỏi kết quả.

Trả về DUY NHẤT JSON một dòng: {{"facts": {{"thang_dong_bhtn": 60}}, "vung": null}}"""


def _wanted(facts: list[str]) -> str:
    return "\n".join(f"- {name}: {_FACTS[name][0]}" for name in facts)


def _clean(raw, facts: list[str]) -> tuple[dict, str | None] | None:
    """JSON của LLM → ({fact hợp lệ}, vùng) — sai kiểu/ngoài biên thì bỏ dữ kiện đó."""
    match = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    got: dict = {}
    raw_facts = data.get("facts") if isinstance(data.get("facts"), dict) else {}
    for name in facts:
        value = raw_facts.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        lo, hi = _BOUNDS[name]
        if lo <= value <= hi:
            got[name] = _int(value)
    vung = str(data.get("vung") or "").strip().upper()
    return got, _REGION.get(vung)


def _extract(query: str, facts: list[str]) -> tuple[dict, str | None] | None:
    from src.config import get_settings
    from src.rag.context import mark_degraded
    from src.rag.generator import gemini_generate

    models = [m.strip() for m in get_settings().gemini_judge_models.split(",") if m.strip()]
    try:
        raw = gemini_generate(_EXTRACT_PROMPT.format(query=query, facts=_wanted(facts)),
                              models=models or None, log_input=query, name="extract-calc-facts")
    except Exception as exc:  # LLM hỏng: không có phép tính, câu trả lời rơi về RAG
        mark_degraded("calculate_failed")
        logger.warning("calculate: trích dữ kiện lỗi, trả lời bằng RAG: {}", exc)
        return None
    cleaned = _clean(raw, facts)
    if cleaned is None:
        mark_degraded("calculate_failed")
        logger.warning("calculate: JSON dữ kiện không đọc được ({!r}), trả lời bằng RAG", (raw or "")[:120])
    return cleaned


# ── Lắp khối cho prompt ────────────────────────────────────────────────────────

def _min_wage(vung: str | None, as_of: str) -> int | None:
    if not vung:
        return None
    from src.rag import tables

    found = tables.lookup({"table_id": "muc_luong_toi_thieu", "vung": vung, "nam": None}, as_of)
    return found["rows"][0]["thang_dong"] if found and found["rows"] else None


def _render(formula: dict, result: dict, as_of: str) -> str:
    head = f"**Phép tính đã xác minh — {formula['title']} (nguồn: {formula['refs']})**"
    lines = list(result["steps"])
    if result.get("note"):
        lines.append(f"- Lưu ý: {result['note']}.")
    if formula.get("caveat"):
        lines.append(f"- Điều kiện áp dụng: {formula['caveat']}.")
    return head + "\n" + "\n".join(lines)


def _formula_only(formula: dict, missing: list[str]) -> str:
    need = "; ".join(f"{_FACTS[name][0]} ({_FACTS[name][1]})" for name in missing)
    return (f"**Công thức áp dụng — {formula['title']} (nguồn: {formula['refs']})**\n"
            f"- Thiếu dữ kiện để tính: {need}. Hãy nêu công thức và hỏi lại đúng những dữ kiện này.")


def block_for(query: str, as_of: str) -> str:
    """Khối phép tính cho prompt; '' nếu câu không phải bài tính hoặc LLM trích dữ kiện hỏng."""
    ids = detect(query or "")
    if not ids:
        return ""
    as_of = as_of or date.today().isoformat()
    picked = [f for fid in ids if (f := _version(fid, as_of))]
    if not picked:
        return ""
    facts_needed = list(dict.fromkeys(name for f in picked for name in f["facts"]))
    extracted = _extract(query, facts_needed)
    if extracted is None:
        return ""
    got, llm_vung = extracted
    vung = llm_vung
    if not vung:
        m = _REGION_RE.search(query or "")
        vung = _REGION[m.group(1).upper()] if m else None
    ctx = {"vung": vung, "as_of": as_of, "min_wage": _min_wage(vung, as_of)}

    blocks = []
    for formula in picked:
        missing = [name for name in formula["facts"] if name not in got]
        if missing:
            blocks.append(_formula_only(formula, missing))
            continue
        blocks.append(_render(formula, formula["compute"](got, ctx), as_of))
    return "\n\n".join(blocks) + f"\n(Áp dụng tại ngày tra cứu {_date(as_of)}.)"
