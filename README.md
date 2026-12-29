# PipelineDeepAgent

Pipeline cố định (static) sinh unit test cho C++, Python và Java:

```
analyze -> solve -> generate -> fix -> audit --(dừng?)--> END
                       ^                 |
                       +--- vòng tiếp ---+
```

Không có LLM điều phối. Thứ tự các stage và quyết định lặp là code Python trong
`src/pipeline.py`. Mỗi stage là một agent riêng, dùng prompt, tool và quyền của
subagent tương ứng trong `deep-agents-unittest`:

| Stage | Agent gốc | Việc làm | Quyền |
|---|---|---|---|
| `analyze` | code-analyzer | Đọc code, liệt kê hàm, nhánh, kiểu, header | chỉ đọc |
| `solve` | path-solver | Giải điều kiện nhánh bằng Z3 | chỉ đọc |
| `generate` | test-generator | Viết hoặc mở rộng file test | ghi file, không build |
| `fix` | test-fixer | Build, chạy, sửa test | đầy đủ |
| `audit` | coverage-auditor | Đo coverage, nộp kết quả qua `submit_audit` | đầy đủ |

`analyze` và `solve` chỉ chạy một lần. Từ vòng 2, `generate` nhận thêm kết quả
audit (dòng chưa phủ, cần test gì tiếp) và báo cáo của `fix`.

## Khi nào dừng

`stop_reason` ghi lại lý do:

| `stop_reason` | Ý nghĩa |
|---|---|
| `target_met` | Đạt coverage mục tiêu và mọi test đều pass |
| `no_reachable_gaps` | Phần còn lại không test nào chạm tới được |
| `max_rounds` | Đã đo coverage đủ số vòng tối đa (mặc định 5) |
| `no_improvement` | 2 vòng liên tiếp không tốt hơn vòng tốt nhất |
| `generator_made_no_change` | Vòng 2 trở đi, generator không sửa gì |
| `no_test_file` | Generator không tạo ra file test |
| `audit_not_submitted` | Auditor không nộp kết quả sau 2 lần nhắc |
| `toolchain_missing`, `unmeasurable` | Không đo được coverage |
| `stage_budget_exhausted:<stage>` | Stage dùng hết số bước |
| `error` | Lỗi khác, ví dụ mất kết nối LLM; chi tiết ở trường `error` |

Build lỗi (`build_failed`) không dừng ngay: lỗi được gửi lại cho `generate`.

## Cài đặt và chạy

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # rồi điền LLM_BASE_URL, LLM_API_KEY, LLM_MODEL

python main.py --project <thư mục> --coverage 90 --save runs/demo.json
```

Chỉ test một hàm, ghi vào đúng một file:

```powershell
python main.py --project <thư mục> --output tests/test_parser.cpp `
  --task "Test only Parser::next in src/parser.cpp (lines 40-95)" --save runs/next.json
```

Project C++ cần `make`, `g++`, `lcov`. Trên Windows, dùng image Docker đã build từ
`deep-agents-unittest`:

```powershell
docker run --rm --entrypoint python -v "${PWD}:/app" -w /app deepagents-bench `
  main.py --project examples/demo_calculator --save runs/demo.json
```

Tuỳ chọn khác: `--max-rounds`, `--patience`, `--recursion-limit` (số bước cho
**mỗi** lần chạy một stage).

File `--save` chứa báo cáo từng stage, `history` (audit mỗi vòng), `records`
(token, thời gian, tool đã gọi của từng stage) và `stop_reason`.

## Khi so sánh với deep agent

- `total_tokens` ở đây tính mọi lời gọi LLM. Bên `deep-agents-unittest`, trường
  tương đương là `all_total_tokens`; `total_tokens` bên đó chỉ tính orchestrator.
- Coverage trong `history` do auditor báo cáo và chỉ dùng để điều khiển vòng lặp.
  Số liệu báo cáo nên đo lại độc lập trên file test cuối.
- Tool `coverage_report` có thêm `start_line`/`end_line` để đo riêng một hàm. Bản
  gốc không có, và chỉ liệt kê 40 dòng chưa phủ đầu tiên của mỗi file.

## Test

```powershell
python -m pytest
```

Trên Windows, 11 test trong `test_build.py` và `test_coverage.py` lỗi vì cần
`make` và shell Linux; chạy trong container thì đạt.
