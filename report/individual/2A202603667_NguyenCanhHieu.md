# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Nguyễn Cảnh Hiếu
- MSSV: 2A202603667
- Link repo và commit code đã chạy: https://github.com/canhhieu02/K5-L3A-Track3-Day18-NguyenCanhHieu-2A202603667-MemorySystems4Agent — commit code đã chạy (tạo log trong `lab/results/`): `d1dd1762bea334dc27e2e53c19ffc8b96733cd49`
- Môi trường: Windows 11, Python 3.12.10, venv `.venv`, chỉ cài `lab/config/requirements.txt` (offline).

```bash
python -m venv .venv && .venv\Scripts\activate
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py          # FROZEN OK: 39/39
python lab/tools/test_lab.py -q           # 51 passed
python lab/src/benchmark.py
```

## Thiết kế CP1–CP3

**Ba lớp memory.** (1) *Short-term*: recent messages của từng thread trong `CompactMemoryManager`. (2) *Persistent*: `state_dir/profiles/<user>/User.md`, đọc lại được khi tạo instance mới. (3) *Compact*: khi tổng token (summary + messages) vượt `threshold_tokens` và còn phần cũ ngoài `keep_messages`, phần cũ được nén vào summary.

- **Estimator** (`estimate_tokens`): `ceil(len(strip)/4)`, 0 cho chuỗi rỗng; hai agent và benchmark dùng chung.
- **Hồ sơ** (`UserProfileStore`): `User.md` dạng `- key: value` theo `PROFILE_FIELDS`. `upsert_facts` ghi đè field đơn (correction) và gộp field danh sách (`response_style`, `interests`). Ghi với `newline=""` để `file_size` khớp byte UTF-8 trên Windows.
- **Bảo vệ đường dẫn** (`path_for`): chỉ giữ `[A-Za-z0-9_-]`; ID bị làm sạch thì thêm hash 8 ký tự để hai ID khác nhau không trùng file; kiểm tra `resolve().is_relative_to(root)`; ID rỗng → `ValueError`.
- **Trích fact** (`extract_profile_updates`): bỏ câu hỏi (kết thúc `?` hoặc đuôi "là gì/ở đâu/không"). Nơi ở chỉ nhận địa danh đứng ngay sau "ở/tại", bỏ nếu 20 ký tự trước có phủ định ("không còn", "chứ không", "trước đó") hoặc mệnh đề sau có nhiễu ("họp", "công tác", "đùa"). Nghề: bỏ mệnh đề chứa "đùa", "không còn", "đừng".
- **Summary** (`summarize_messages`): giữ fact dạng `- key: value` (kế thừa từ summary cũ, fact mới ghi đè) + tối đa 6 ghi chú ≤ 80 ký tự.
- **Tách user/thread**: hai agent dùng khóa nội bộ `user_id + thread_id`; counter công khai theo `thread_id` cộng dồn các khóa đó.
- **Advanced** (`_reply_offline`): extract → upsert `User.md` → append user → đo prompt (profile + summary + recent) → trả lời từ hồ sơ → append assistant → cộng token. Câu trả lời (`compose_answer`) chỉ nêu giá trị **hiện tại** của field được hỏi.
- **Baseline**: đọc lại các câu user trong chính thread đó bằng cùng extractor, không ghi file; prompt = toàn bộ lịch sử thread.

## Hai bảng benchmark CP4

Log: `lab/results/benchmark.txt` (`compact_threshold_tokens=600`, `compact_keep_messages=4`).

**Standard** — 10 conversation · 101 lượt · 14 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---|---|---|---|---|---|
| Baseline | 2562 | 10924 | 0.000 | 1.000 | 0 | 0 |
| Advanced | 2500 | 17963 | 1.000 | 5.000 | 314 | 0 |

**Long-Context Stress** — 1 conversation · 16 lượt · 3 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---|---|---|---|---|---|
| Baseline | 2614 | 21330 | 0.000 | 1.000 | 0 | 0 |
| Advanced | 2617 | 8487 | 1.000 | 5.000 | 217 | 7 |

- **Quality (0–5)** = `5 × (0.7·recall + 0.2·length_ok + 0.1·no_dodge)`; `length_ok` = 1 nếu dài 10–300 ký tự, ngược lại 0.5; `no_dodge` = 0 nếu câu trả lời chứa "chưa có thông tin"/"không biết". Đây là heuristic, không phải đánh giá ngữ nghĩa.
- **Recall**: NFC + `casefold()`; đủ chuỗi = 1, một phần = 0.5, không có hoặc expected rỗng = 0.
- **Phạm vi đếm**: token, prompt và compaction cộng trên mọi training thread và recall thread; memory growth = tổng kích thước `User.md` của các user trong suite, sau trừ trước.
- **State sạch**: mỗi agent của mỗi suite dùng `TemporaryDirectory` riêng qua `dataclasses.replace(config, state_dir=...)`. Hai lần chạy cho output giống hệt nhau (`diff` rỗng).

## Phân tích và test CP5

- **Recall qua instance mới**: Advanced đọc `User.md` từ đĩa nên recall = 1.0. Baseline = 0 vì mọi câu recall chạy trên thread mới.
- **Advanced tốn hơn ở hội thoại ngắn**: với Standard, mỗi conversation khoảng 10 lượt, chưa chạm ngưỡng 600 nên không có lần compact nào. Advanced phải mang thêm hồ sơ ở mọi lượt, nên prompt cao hơn Baseline (17963 so với 10924, +64%).
- **Thread dài**: ở Stress, Baseline đọc lại toàn bộ lịch sử ở mọi lượt (21330). Advanced nén 7 lần, chỉ còn 8487 (−60%). *Agent tokens only* của hai bên gần bằng nhau (khoảng 2600) vì chỉ số này không tính lịch sử bị lặp lại.
- **Summary sau stress**: còn 136 token (tổng các lượt user là 2322 token), vẫn giữ tên, Đà Nẵng, MLOps engineer và style.
- **Memory growth**: 314 B / 217 B. Hồ sơ tăng theo số field, không tăng theo số lượt, vì field đơn được ghi đè và field danh sách được gộp.
- **Rủi ro**:
  - Fact bị trích sai sẽ nằm lâu trong hồ sơ.
  - Summary chỉ giữ 6 ghi chú ngắn nên mất phần nội dung tin tức của stress test (Artemis III, X-59…) và các khái quát kiểu "readiness/externality".
  - Recall so khớp chuỗi không phát hiện được câu trả lời chứa thêm thông tin sai. Vì vậy test correction phải kiểm cả chuỗi *không* được xuất hiện.
- **Giới hạn heuristic**:
  - Extractor là rule-based tiếng Việt, chỉ nhận địa danh có trong `KNOWN_LOCATIONS`, và tên phải viết hoa chữ cái đầu.
  - Recall = 1.0 phản ánh việc rule khớp kiểu câu của dataset, không chứng minh hiểu ngôn ngữ tổng quát.

**Bốn test cá nhân** (`lab/tests/student/test_agents.py`, dùng dữ liệu ngoài dataset: Hải Yến, Quy Nhơn, Cần Thơ, Bangkok, data engineer):
1. `test_user_markdown_read_write_edit`: đọc file chưa có, sửa đúng một lần, đọc lại sau khi tạo store mới, cô lập user, correction qua `upsert_facts`.
2. `test_compact_trigger`: nén ≥ 2 lần, recent giữ nguyên văn và đúng thứ tự, fact ở lượt đầu còn trong summary, thread khác có 0 lần nén.
3. `test_cross_session_recall`: instance mới + thread mới vẫn nhớ; correction; câu hỏi và nơi công tác không ghi đè hồ sơ; Baseline quên ở thread mới và không tạo `User.md`.
4. `test_compact_reduces_prompt_load_on_long_thread`: prompt của Advanced < Baseline, tỉ lệ Baseline/Advanced tăng theo độ dài thread.

Log: `lab/results/pytest-core.txt` (27 passed), `lab/results/pytest-student.txt` (11 passed: 4 test cốt lõi + 7 test bonus).

**Kiểm tra test có bắt lỗi** (chạy trên bản sao tạm, không sửa repo): (a) compact bỏ summary cũ → `test_compact_trigger` fail; (b) Baseline dùng chung lịch sử theo user → `test_cross_session_recall` fail; (c) Advanced không đọc hồ sơ → `test_cross_session_recall` fail.

**Lỗi đã tìm và sửa**:
- Regex đồ uống bắt nhầm cụm "đồ uống và món ăn yêu thích" thành đồ uống. Sửa bằng `(?<!đồ )uống`, sau đó kiểm lại toàn bộ các lượt trong dataset.
- Lần sửa "không thích Java, thích Python" theo từng mệnh đề làm mất "AI" trong "thích Python, AI ứng dụng". Sửa: xét ý "thích" trên cả câu và chỉ loại mệnh đề phủ định.
- Một assertion của test cá nhân luôn đúng (`or memory_file_size == 0`). Đã thay bằng so sánh danh sách `User.md` trước và sau.

## Bonus và tự đánh giá

Log bonus offline: `lab/results/bonus-offline.txt` (`python lab/src/benchmark.py --bonus`, chạy 2 lần cho kết quả giống hệt). Log live: `lab/results/live-benchmark.txt`. Test: `lab/tests/student/test_bonus.py` (7 test, nằm trong `pytest-student.txt`: 11 passed).

**B1 — Confidence threshold.** `extract_profile_candidates` gán điểm tin cậy cho từng câu: câu mơ hồ ("hình như", "có lẽ", "chắc là", "dự định"…) = 0.4; câu khẳng định = 0.8; câu đính chính rõ ("giờ mình", "hiện tại", "vẫn ở"…) = 0.95. Advanced chỉ ghi `User.md` khi điểm ≥ `config.confidence_threshold` (0.7). Baseline không bị ảnh hưởng vì không có hồ sơ.

| Ngưỡng | Sau "ở Huế, data engineer" + 2 câu mơ hồ (Đà Lạt, product manager) | Sau "Giờ mình chuyển sang sống ở Đà Lạt rồi." |
|---|---|---|
| 0.0 (trước) | Đà Lạt; product manager ❌ | Đà Lạt; product manager |
| 0.7 (sau) | Huế; data engineer ✅ | Đà Lạt; data engineer ✅ |

Ảnh hưởng lên benchmark bắt buộc: recall, prompt và memory growth không đổi; 0 fact bị bỏ qua. Lần thử đầu, khi danh sách từ khóa còn có "nếu", B1 bỏ nhầm 2 fact thật ("…ở Huế … nếu cần", "Nếu bạn giải thích, hãy trả lời ngắn gọn") → đã bỏ từ "nếu". Rủi ro: từ khóa mơ hồ là heuristic, có thể chặn fact đúng hoặc bỏ lọt câu mơ hồ diễn đạt kiểu khác.

**B2 — Memory decay.** Bật bằng `MEMORY_DECAY_DAYS` (mặc định 0 = tắt). Metadata `mentions` và `last_seen` lưu trong file `memory_meta.json` riêng, không đưa vào prompt. Fact hết hạn khi `số ngày từ lần nhắc cuối > decay_days × số lần nhắc` thì bị xóa khỏi `User.md`. `name` được bảo vệ; fact được nhắc lại sau khi bị quên sẽ được học lại. Kịch bản (decay 30 ngày, đồng hồ giả):

| Ngày hỏi | Decay tắt | Decay bật |
|---|---|---|
| 20 | Hải Yến; Quy Nhơn; trà đào | Hải Yến; Quy Nhơn; trà đào |
| 45 | Hải Yến; Quy Nhơn; trà đào | Hải Yến; Quy Nhơn; **đồ uống: chưa có** (nhắc 1 lần) |
| 120 | Hải Yến; Quy Nhơn; trà đào | Hải Yến; **nơi ở: chưa có**; đồ uống: chưa có |

Tác động: hồ sơ gọn hơn, fact cũ không còn đúng sẽ tự biến mất. Đổi lại, recall giảm với fact **vẫn đúng** nhưng ít được nhắc (đồ uống ở ngày 45). Vì vậy decay để mặc định tắt và không áp cho tên.

**B3 — Live mode.**
- Cả hai agent dùng `build_chat_model(config.model)`, chỉ bật khi `config.live_mode` và không `force_offline`, nên core và test luôn chạy offline.
- LLM chỉ sinh câu trả lời. Memory vẫn do code quản lý: Advanced đưa `User.md` + summary + recent vào system prompt; Baseline chỉ đưa lịch sử thread.
- Có thêm bộ đếm input token do provider báo về. Lỗi gọi API chỉ báo loại lỗi và provider, không in key; output `--live` có thêm bước redact.
- Chạy: `pip install -r lab/config/requirements-live.txt` trong `.venv-live`, điền `.env`, rồi chạy `python lab/src/benchmark.py --live` (mặc định chỉ suite Stress: 19 lời gọi/agent, để tiết kiệm chi phí).
- Đã kiểm chứng không cần key:
  - Fake model (2 test): prompt có `User.md`, đếm usage, `force_offline` không tạo model, lỗi không lộ key.
  - Bản LangChain thật (langchain-core 1.8.5) nhận đúng định dạng message.
  - `build_chat_model` tạo được ChatOpenAI, ChatAnthropic, ChatGoogleGenerativeAI và ChatOpenRouter.
- **Kết quả live thật** (`lab/results/live-benchmark.txt`; Gemini `gemini-3.5-flash-lite`, gói free; suite Stress; `LIVE_MIN_INTERVAL=7`; tổng 262 s; log đã kiểm tra không chứa key):

  | Agent | Agent tokens | Prompt tokens (ước lượng) | Recall | Quality | Growth (B) | Compactions | Input tokens provider báo | Thời gian (s) |
  |---|---|---|---|---|---|---|---|---|
  | Baseline (offline) | 2614 | 21330 | 0.000 | 1.000 | 0 | 0 | — | 0.1 |
  | Baseline (live) | 4317 | 35286 | 0.000 | 1.500 | 0 | 0 | 38286 | 126.7 |
  | Advanced (offline) | 2617 | 8487 | 1.000 | 5.000 | 217 | 7 | — | 0.1 |
  | Advanced (live) | 4905 | 13085 | 1.000 | 4.833 | 217 | 28 | 14906 | 132.8 |

  - **Kết luận giữ nguyên khi dùng LLM thật**: Advanced nhớ qua phiên (recall 1.0), Baseline thì không (0.0). Theo token provider báo, Advanced dùng ít input hơn **61%** (14906 so với 38286), tương đương mức giảm 60% đo offline.
  - **Câu trả lời live dài hơn** (agent tokens tăng 65–87%) nên lịch sử đầy nhanh hơn: Advanced live compact 28 lần (offline chỉ 7), và prompt của mọi agent đều tăng.
  - **Estimator `len/4` so với tokenizer thật**: với Baseline live, ước lượng 35286 còn provider báo 38286 → ước lượng thấp hơn khoảng 8%. Đủ để so sánh tương đối, nhưng không dùng làm hóa đơn.
  - **Hồ sơ giống hệt** (217 B) ở cả offline và live, vì memory do code quản lý chứ không do LLM.
  - Quality live của Advanced là 4.833 (offline 5.0): câu trả lời live có thể dài hơn 300 ký tự nên bị trừ điểm độ dài trong heuristic.
- **Chi phí**: 0đ (gói free Gemini, 38 lời gọi). Tham khảo: Baseline cần khoảng 2,6 lần input token so với Advanced. Nếu dùng gói trả phí, chi phí input tăng theo đúng tỉ lệ đó.
- **Sự cố khi chạy**: `gemini-2.5-flash` → `GoogleModelNotFoundError`; `gemini-3.5-flash` → `504 DEADLINE_EXCEEDED`, và SDK tự thử lại ngầm làm lệnh treo hơn 13 phút. Đã sửa: tắt retry ngầm của SDK (`max_retries=1`), đặt timeout 60 s, và để `invoke_live` tự thử lại lỗi 429/5xx có thông báo.
- Rủi ro: tốn phí và có độ trễ; câu trả lời không xác định 100% nên recall chấm chuỗi có thể dao động; dữ liệu hội thoại bị gửi tới bên thứ ba (không dùng dữ liệu cá nhân thật).

| Mã | Tự chấm | Ghi chú |
|---|---:|---|
| C1 | 5/5 | test cp1 estimator pass |
| C2 | 10/10 | CRUD, isolation, path containment pass |
| C3 | 15/15 | trigger, recent, summary kế thừa, giảm prompt |
| C4 | 10/10 | test cp2 pass |
| C5 | 15/15 | nhớ sau restart, prompt gồm profile + summary + recent |
| C6 | 10/10 | correction/nhiễu/tách user pass; heuristic còn giới hạn |
| C7 | 10/10 | 6 cột, công thức quality |
| C8 | 10/10 | test spy pass, 2 lần chạy giống nhau |
| C9 | 5/5 | 4 test có assertion thật, đã kiểm bằng biến thể sai |
| C10 | 10/10 | báo cáo + 3 log |
| **Tổng** | **100/100** | tự đánh giá, TA quyết định |
| B1 | 3/3 | có ca thấp/cao, so trước/sau, test |
| B2 | 3/3 | test thời gian xác định, giải thích tác động recall |
| B3 | 4/4 | code dùng provider config, log live thật đã kiểm tra không có key, so offline/live, chi phí/rủi ro |
| **Bonus** | **10/10** | tự đánh giá, TA quyết định |

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI**: Claude Code (Anthropic) viết phần lớn code trong `lab/src/`, các test cá nhân (gồm `test_bonus.py`), phần bonus B1–B3 và bản nháp báo cáo này, theo yêu cầu của tôi. Tôi tự đọc lại code, chạy test và benchmark, và chịu trách nhiệm giải thích.
- **Phần tôi tự quyết định và thực hiện:**
  - Chọn làm cả 3 bonus.
  - Chọn provider Gemini (gói free) cho live mode; tự tạo API key trên Google AI Studio và tự điền vào `.env` ở máy, không chia sẻ key cho AI hay đưa vào repo.
  - Khi `gemini-2.5-flash` báo không tìm thấy model và `gemini-3.5-flash` bị 504, tôi quyết định chuyển sang `gemini-3.5-flash-lite`.
  - Yêu cầu rà soát danh sách file trước khi nộp, đảm bảo `.env` và các ghi chú riêng không bị push.
- **Cách tôi kiểm chứng:**
  - Không tin vào mô tả của AI mà dựa trên output chạy thật: `check_frozen` OK 39/39, toàn bộ 58 test pass, benchmark chạy 2 lần cho kết quả giống hệt, log live đã được kiểm tra không chứa API key.
  - Bài cũng được chạy lại trên một bản sao sạch (không có `.env`, không có `state/`) và cho cùng kết quả.
- **Hiểu biết về thiết kế:** tôi nắm được các ý chính và giải thích được trong phần trên:
  - Ba lớp memory (recent messages, `User.md`, summary).
  - Vì sao Advanced tốn token hơn ở hội thoại ngắn nhưng ít hơn khoảng 60% ở hội thoại dài.
  - Cách xử lý correction/nhiễu và giới hạn của cách làm dựa trên rule tiếng Việt.
  - Chi tiết từng dòng code chủ yếu do AI viết.
- **Tài liệu**: `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/student_guide.md`, autograder `lab/tests/autograder/test_lab.py`.
- **Khó khăn**: tách nơi ở thật khỏi nơi đi họp và câu đính chính trong tiếng Việt; giữ fact qua nhiều lần compact; phân biệt hai loại token khi đo.
