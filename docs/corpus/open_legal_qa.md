# Bộ QA pháp luật mở (ứng viên gold độc lập)

Tải bằng `scripts/fetch_open_legal_qa.py --out <thư mục ngoài repo>`; dữ liệu không commit.

| Bộ | Licence | Dùng làm | Số dòng (đo 2026-12-11) |
|---|---|---|---|
| [Dang-DN-VN/vietnamese-legal-qa-mini-300](https://huggingface.co/datasets/Dang-DN-VN/vietnamese-legal-qa-mini-300) | MIT | ứng viên `answer`: câu lao động/BHXH (lọc từ khoá) | 300 → 32 |
| [NamSyntax/Vietnamese-Legal-QA-RAG](https://huggingface.co/datasets/NamSyntax/Vietnamese-Legal-QA-RAG) | Apache-2.0 | ứng viên `out_of_scope`: luật môi trường/doanh nghiệp, ngoài corpus này | 420 → 402 |

Giới hạn (đọc trước khi dùng):
- Chưa chạy hệ thống trên các câu này (đêm không có LLM/index) → chưa có số đo nào.
- Dang: đáp án mẫu dạng văn xuôi do LLM sinh rồi người duyệt (theo README nguồn), **không có điều khoản gốc**, nên chỉ chấm được đáp án, không chấm được truy hồi. Có câu lặp ý.
- NamSyntax: không có câu lao động nào đáng kể; nhãn `unanswerable` của họ nghĩa "đoạn ngữ cảnh không nói", khác nghĩa `out_of_scope` ở đây — ta chỉ dùng câu hỏi, coi cả bộ là ngoài corpus. Một số câu nhắc "tiền lương/thù lao" trong luật doanh nghiệp đã bị loại để tránh mơ hồ.
- Nhãn do lọc từ khoá, `reviewed: false`; người duyệt trước khi tính số chính thức.
