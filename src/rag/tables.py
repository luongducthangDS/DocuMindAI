"""Bảng số liệu có cấu trúc, trích từ corpus ngay lúc ingest.

Corpus đã bị làm phẳng bảng thành văn xuôi khi acquire, theo đúng khuôn mà bước đó giữ lại:
  • Nghị định lương tối thiểu — mỗi vùng một dòng:
    "Vùng I: mức lương tối thiểu tháng 5.310.000 đồng/tháng; mức lương tối thiểu giờ 25.500 đồng/giờ."
  • Nghị định tuổi nghỉ hưu — mỗi giới một dòng:
    "Lao động nam — năm nghỉ hưu và tuổi nghỉ hưu: 2021: 60 tuổi 3 tháng; …; Từ năm 2028 trở đi: 62 tuổi."
Nên "parse bảng" ở đây là parser theo MẪU đó, không phải đọc ASCII table — và mọi số lấy được
đều nằm trong `source_snippet` của đúng đoạn nguồn (tests/test_tables.py kiểm phủ).

Registry sinh trong `scripts/ingest_documents.py` → `data/tables/tables.json` (commit, Docker
COPY). Runtime chỉ đọc file + lọc theo `as_of_date`; không parse lại, không phụ thuộc model.
Thiếu file ⇒ intent table_lookup quay về RAG thường (không crash).

Khối "đã xác minh" là câu trả lời CÓ THẨM QUYỀN, nên thà bỏ còn hơn trích nhầm phiên bản:
  • câu nêu một NĂM khác với bảng đang hiệu lực ⇒ chỉ trả lời khi MỘT phiên bản phủ trọn năm đó;
  • câu nêu số hiệu văn bản ("theo Nghị định 74/2024") ⇒ không chèn khối, để RAG lấy đúng văn bản;
  • câu nêu nhiều vùng ("vùng I và vùng II") ⇒ parse_query trả None (đó là câu so sánh).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from loguru import logger

OPEN = "9999-12-31"
TABLES_PATH = Path(__file__).resolve().parents[2] / "data" / "tables" / "tables.json"

_WAGE_RE = re.compile(
    r"Vùng\s+(IV|III|II|I)\s*:\s*mức lương tối thiểu tháng\s+([\d.]+)\s*đồng/tháng;\s*"
    r"mức lương tối thiểu giờ\s+([\d.]+)\s*đồng/giờ",
    re.IGNORECASE,
)
_RETIRE_HEAD_RE = re.compile(
    r"Lao động\s+(nam|nữ)\s*—\s*năm nghỉ hưu và tuổi nghỉ hưu:\s*(.+)", re.IGNORECASE
)
_RETIRE_YEAR_RE = re.compile(r"(\d{4})\s*:\s*(?:đủ\s*)?(\d+)\s*tuổi(?:\s*(\d+)\s*tháng)?")
_RETIRE_FLOOR_RE = re.compile(r"Từ năm\s+(\d{4})\s+trở đi:\s*(?:đủ\s*)?(\d+)\s*tuổi")

_REGION = {"I": "I", "II": "II", "III": "III", "IV": "IV", "1": "I", "2": "II", "3": "III", "4": "IV"}
_REGION_ORDER = {"I": 1, "II": 2, "III": 3, "IV": 4}


def _int(text: str) -> int:
    return int(text.replace(".", "").replace(",", ""))


def _money(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _date(iso: str) -> str:
    parts = (iso or "").split("-")
    return f"{parts[2]}/{parts[1]}/{parts[0]}" if len(parts) == 3 else iso


def _entry(meta: dict, table_id: str, title: str, dieu_khoan: str, rows: list[dict],
           columns: list[str], snippet: str) -> dict:
    return {
        "table_id": table_id,
        "title": title,
        "doc_id": meta.get("doc_id", ""),
        "so_hieu": meta.get("so_hieu", ""),
        "dieu_khoan": dieu_khoan,
        "effective_from": meta.get("effective_from", ""),
        "effective_to": meta.get("effective_to") or OPEN,
        "columns": columns,
        "rows": rows,
        "source_snippet": snippet[:600],
    }


def extract(text: str, meta: dict) -> list[dict]:
    """Bảng trong MỘT đoạn văn bản (một Điều). Trả [] nếu đoạn không chứa bảng đã biết."""
    out: list[dict] = []
    dieu = meta.get("dieu") or 0
    wage = _WAGE_RE.findall(text or "")
    if len(wage) == 4:
        rows = sorted(({"vung": _REGION[v.upper()], "thang_dong": _int(m), "gio_dong": _int(h)}
                       for v, m, h in wage), key=lambda r: _REGION_ORDER[r["vung"]])
        out.append(_entry(meta, "muc_luong_toi_thieu", "Mức lương tối thiểu theo vùng",
                          f"Điều {dieu} khoản 1" if dieu else "Điều 3",
                          rows, ["vung", "thang_dong", "gio_dong"], "\n".join(wage_lines(text))))
    retire: list[dict] = []
    for gender, line in _RETIRE_HEAD_RE.findall(text or ""):
        g = gender.lower()
        for year, age, months in _RETIRE_YEAR_RE.findall(line):
            retire.append({"gioi_tinh": g, "nam": int(year), "tuoi": int(age), "thang": int(months or 0)})
        for start, age in _RETIRE_FLOOR_RE.findall(line):
            retire.append({"gioi_tinh": g, "tu_nam": int(start), "tuoi": int(age), "thang": 0})
    if {r["gioi_tinh"] for r in retire} == {"nam", "nữ"}:
        retire.sort(key=lambda r: (r["gioi_tinh"], r.get("nam") or r.get("tu_nam") or 0))
        out.append(_entry(meta, "tuoi_nghi_huu", "Lộ trình tuổi nghỉ hưu",
                          f"Điều {dieu} khoản 2" if dieu else "Điều 4 khoản 2",
                          retire, ["gioi_tinh", "nam", "tuoi", "thang"],
                          "\n".join(m.group(0) for m in _RETIRE_HEAD_RE.finditer(text))))
    return out


def wage_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if _WAGE_RE.search(line)]


def build(docs) -> dict:
    """`docs`: iterable[(doc_id, [chunks])] — chunk có `.text` và `.metadata`."""
    tables: dict[tuple, dict] = {}
    for doc_id, chunks in docs:
        for chunk in chunks:
            for table in extract(chunk.text, chunk.metadata or {}):
                key = (table["table_id"], table["effective_from"], table["doc_id"])
                tables.setdefault(key, table)
    ordered = sorted(tables.values(), key=lambda t: (t["table_id"], t["effective_from"]))
    logger.info("tables: {} bảng có cấu trúc ({})", len(ordered),
                ", ".join(sorted({t["table_id"] for t in ordered})) or "không có")
    return {"version": 1, "tables": ordered}


def write(registry: dict, path: Path | None = None) -> Path:
    path = Path(path or TABLES_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registry, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


@lru_cache(maxsize=1)
def load() -> list[dict]:
    try:
        return json.loads(TABLES_PATH.read_text(encoding="utf-8")).get("tables", [])
    except FileNotFoundError:
        logger.warning("tables: {} không có — table_lookup quay về RAG", TABLES_PATH)
        return []
    except (json.JSONDecodeError, AttributeError) as exc:
        logger.warning("tables: registry hỏng ({}), bỏ qua", exc)
        return []


_YEAR_RE = re.compile(r"(?:năm|từ năm|vào năm)\s*(20\d\d)|\b(20\d\d)\b")
_REGION_RE = re.compile(r"vùng\s*(IV|III|II|I|[1-4])\b", re.IGNORECASE)
# Số hiệu văn bản ("74/2024", "135-2020-ND-CP"). Ngày dd/mm/yyyy không khớp nhờ lookbehind
# và \b: "07/2024" trong "01/07/2024" bị loại vì đứng sau "/".
_DOC_REF_RE = re.compile(r"(?<![\d/-])\b\d{1,3}[-/](?:19|20)\d{2}\b")
# Năm gắn với việc nghỉ hưu ("nghỉ hưu năm 2030", "năm 2026 … nghỉ hưu"). Năm của VĂN BẢN
# ("theo Luật BHXH 2024") đứng xa chữ "nghỉ hưu" nên không khớp — đo trên gold: nếu không tách,
# câu hỏi về trợ cấp hằng tháng bị chèn tuổi hưu.
_RETIRE_YEAR_NEAR_RE = re.compile(
    r"nghỉ hưu\D{0,40}?\b(20\d\d)\b|\b(20\d\d)\b\D{0,40}?nghỉ hưu", re.IGNORECASE)
_NOW_RE = re.compile(r"năm nay|hiện nay", re.IGNORECASE)
# Câu thật sự hỏi một con số TUỔI. "Tuổi nghỉ hưu của lao động nam và nữ năm 2026?" không có
# "bao nhiêu" nhưng nêu chủ đề + năm + giới nên vẫn tra được (xem parse_query).
_AGE_ASK_RE = re.compile(
    r"(?:bao nhiêu|mấy)\s+tuổi|tuổi\s+(?:nào|bao nhiêu)|tuổi nghỉ hưu\b[^?]{0,30}?\b(?:bao nhiêu|nào)"
    r"|(?:ở|đến)\s+(?:độ\s+)?tuổi", re.IGNORECASE)
# Bảng chỉ có dòng "điều kiện bình thường": nghỉ hưu sớm/muộn (nặng nhọc, suy giảm, chuyên môn
# cao) là ô khác — chèn tuổi thường vào câu đó là đưa số SAI, nên bỏ hẳn khối.
_RETIRE_SPECIAL_RE = re.compile(
    r"nặng nhọc|độc hại|nguy hiểm|sớm hơn|cao hơn|chuyên môn|kỹ thuật|suy giảm|khuyết tật",
    re.IGNORECASE)


def _year(q: str) -> int | None:
    m = _YEAR_RE.search(q)
    return int(next(x for x in m.groups() if x)) if m else None


def parse_query(query: str) -> dict | None:
    """Câu hỏi → (table_id, khóa tra). Chỉ regex — không đọc file, dùng được cho cue.

    Nhiều vùng trong một câu ("vùng I và vùng II") ⇒ None: đó là câu so sánh, một dòng
    của khối xác minh sẽ trả lời thiếu."""
    q = query or ""
    if "lương tối thiểu" in q.lower():
        regions = {_REGION[m.upper()] for m in _REGION_RE.findall(q)}
        if len(regions) == 1:
            return {"table_id": "muc_luong_toi_thieu", "vung": regions.pop(), "nam": _year(q)}
    # "Việt Nam" chứa "Nam": chỉ đọc giới khi câu nói tới "lao động"/"giới". Câu nêu cả
    # hai giới ("lao động nam và nữ") ⇒ gioi_tinh=None để trả cả hai dòng.
    genders = {g.lower() for g in re.findall(r"\b(nam|nữ)\b", q)} if "lao động" in q.lower() else set()
    explicit_gender = re.findall(
        r"(?:lao động|giới)\s+(nam|nữ)\b|\b(nam|nữ)\s+giới\b", q, re.IGNORECASE)
    genders |= {x or y for x, y in explicit_gender}
    # Chỉ tra bảng tuổi khi câu hỏi HỎI con số tuổi (hoặc nêu chủ đề + năm + giới), và không
    # phải ca nghỉ hưu sớm/muộn mà bảng không có dòng. Đo 2026-11-16: điều kiện cũ ("tuổi nghỉ
    # hưu" xuất hiện) chèn tuổi thường vào 9/24 câu gold không hỏi tuổi, 2 câu lại đưa số SAI
    # (nghỉ hưu sớm do nặng nhọc; tuổi cao hơn cho chuyên môn cao).
    lower = q.lower()
    if "nghỉ hưu" in lower and not _RETIRE_SPECIAL_RE.search(q):
        timed = bool(_RETIRE_YEAR_NEAR_RE.search(q)) or bool(_NOW_RE.search(q))
        if _AGE_ASK_RE.search(q) or "tuổi nghỉ hưu" in lower:
            if timed or explicit_gender:
                return {"table_id": "tuoi_nghi_huu",
                        "gioi_tinh": genders.pop().lower() if len(genders) == 1 else None,
                        "nam": _year(q)}
    return None


def _version(entries: list[dict], as_of: str) -> dict | None:
    live = [e for e in entries if e["effective_from"] <= as_of < (e["effective_to"] or OPEN)]
    return max(live, key=lambda e: e["effective_from"]) if live else None


def _version_for_year(entries: list[dict], year: int) -> dict | None:
    """Phiên bản phủ TRỌN năm — năm đổi mức giữa chừng thì không đoán, trả None."""
    start, end = f"{year}-01-01", f"{year}-12-31"
    live = [e for e in entries if e["effective_from"] <= start and (e["effective_to"] or OPEN) > end]
    return live[0] if live else None


def _retire_row(rows: list[dict], gender: str, year: int) -> dict | None:
    exact = next((r for r in rows if r["gioi_tinh"] == gender and r.get("nam") == year), None)
    if exact:
        return exact
    floor = next((r for r in rows if r["gioi_tinh"] == gender and r.get("tu_nam")), None)
    if floor and year >= floor["tu_nam"]:
        return floor
    earlier = [r for r in rows if r["gioi_tinh"] == gender and r.get("nam") and r["nam"] < year]
    return max(earlier, key=lambda r: r["nam"]) if earlier else None


def lookup(parsed: dict, as_of: str) -> dict | None:
    """{table, rows, note} theo ngày tra cứu; None = bảng chưa có hiệu lực tại ngày đó."""
    entries = [t for t in load() if t["table_id"] == parsed["table_id"]]
    if parsed["table_id"] == "muc_luong_toi_thieu":
        year = parsed.get("nam")
        version = _version_for_year(entries, year) if year else _version(entries, as_of)
        if not version:
            return None
        row = next((r for r in version["rows"] if r["vung"] == parsed["vung"]), None)
        return {"table": version, "rows": [row] if row else [], "note": ""}
    version = _version(entries, as_of)
    if not version:
        return None
    gender = parsed.get("gioi_tinh")
    year = parsed.get("nam") or int((as_of or "2026")[:4])
    genders = [gender] if gender else ["nam", "nữ"]
    rows = [r for g in genders if (r := _retire_row(version["rows"], g, year))]
    return {"table": version, "rows": rows, "note": f"năm nghỉ hưu {year}"}


def render(parsed: dict | None, as_of: str) -> str:
    """Khối số liệu đã xác minh để nối vào prompt; '' nếu không tra được."""
    if not parsed:
        return ""
    found = lookup(parsed, as_of)
    if not found or not found["rows"]:
        return ""
    t = found["table"]
    head = (f"**Bảng đã xác minh (nguồn: {t['so_hieu']}, {t['dieu_khoan']}, "
            f"hiệu lực {_date(t['effective_from'])})**")
    lines = []
    for row in found["rows"]:
        if t["table_id"] == "muc_luong_toi_thieu":
            lines.append(f"- Vùng {row['vung']}: {_money(row['thang_dong'])} đồng/tháng; "
                         f"{_money(row['gio_dong'])} đồng/giờ.")
        else:
            when = f"nghỉ hưu từ năm {row['tu_nam']} trở đi" if row.get("tu_nam") else \
                f"nghỉ hưu năm {row['nam']}"
            months = f" {row['thang']} tháng" if row.get("thang") else ""
            lines.append(f"- Lao động {row['gioi_tinh']}, {when}: {row['tuoi']} tuổi{months}.")
    note = f"\n(Áp dụng tại ngày tra cứu {_date(as_of)}.)"
    return head + "\n" + "\n".join(lines) + note


def block_for(query: str, as_of: str) -> str:
    """Khối số liệu cho prompt. Câu nêu số hiệu văn bản ⇒ '' (để RAG lấy đúng văn bản đó);
    thiếu ngày tra cứu ⇒ hôm nay."""
    if _DOC_REF_RE.search(query or ""):
        return ""
    if not as_of:
        from datetime import date

        as_of = date.today().isoformat()
    return render(parse_query(query), as_of)


def source(query: str, as_of: str) -> dict | None:
    """Thẻ nguồn của khối đã xác minh — cùng điều kiện với `block_for`.

    Số trong khối đến từ registry chứ không từ đoạn được truy hồi, nên model có thể trả lời
    đúng mà không có [N] nào (đo trên app local 2026-11-16). Thẻ này cho số liệu đó một nguồn
    bấm được, độc lập với việc model có trích hay không.
    """
    if _DOC_REF_RE.search(query or ""):
        return None
    if not as_of:
        from datetime import date

        as_of = date.today().isoformat()
    parsed = parse_query(query)
    found = lookup(parsed, as_of) if parsed else None
    if not found or not found["rows"]:
        return None
    table = found["table"]
    return {
        "index": 0,
        "title": table["title"],
        "dieu_header": table["dieu_khoan"],
        "so_hieu": table["so_hieu"],
        "score": 1.0,
        "verified": True,
    }
