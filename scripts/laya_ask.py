"""Probe: send sample queries to laya-serve and score its tool-group answers.

Stdlib only. The gateway does not call Laya; start laya-serve separately:

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install "laya[serve]"
    LAYA_HOST=127.0.0.1 LAYA_PORT=8765 LAYA_DEVICE=cpu LAYA_MODELS=multilingual laya-serve

    python3 scripts/laya_ask.py          # LAYA_URL, LAYA_MODEL, LAYA_MAX_LEN override
"""
import functools
import json
import os
import time
import urllib.request

URL = os.environ.get("LAYA_URL", "http://127.0.0.1:8765")
THRESHOLD = 0.5
MODEL = os.environ.get("LAYA_MODEL", "multilingual")
MAX_LEN = int(os.environ.get("LAYA_MAX_LEN", "0"))  # 0: the checkpoint's own max_len

# Groups as in HoTon-LmR hoton-agent/backend/server/src/ai/chat/tool_groups.rs: tools(), summary(),
# use_when() and AGENT_USE_WHEN. `mcp` is left out: its tools depend on the project's MCP servers.
DEFINITIONS = {
    "web": "Search the web, fetch a URL (web_search, web_fetch). "
           "Use for: news, prices, versions, rates, any URL.",
    "data": "SQL over csv/xlsx, search docx/pdf by meaning (data_import, data_embed, data_match, "
            "data_match_join, data_query, data_write, data_export, doc_index, doc_search). "
            "Use for: count, sum, group, join or match rows of a csv or xlsx; search many documents.",
    "code": "Run commands, start and check the app, code navigation (lsp, run_status, run_project, "
            "bash, monitor). Use for: run or test code, compute a value, start the app.",
    "agent": "Ask the user, plan, sub-agents, skills, workflows, repeat a tool over many files "
             "(ask_user_question, update_plan, skill, workflow, agent, for_each). Use when: the user "
             "must choose or asks you to ask; wants a plan or checklist; names a saved procedure, skill "
             "or workflow; needs helpers investigating in parallel; the same step over many files.",
}
NONE = ("No extra group: chat, thanks, explanation, translation, or only the default file tools "
        "(glob, read, grep, process_file, edit, write, notebook_edit, delete_file).")

# laya keeps only the first 48 tokens of each choice option (common.py build_head), whatever max_len says,
# and still reports truncated=false. So `choice` gets a short form: "use when" first, no tool names.
OPTIONS = {
    "web": "news, prices, weather, versions, rates, any URL; search the web or fetch a page.",
    "data": "count, sum, group, join or match rows of a csv or xlsx; search many docx or pdf documents.",
    "code": "run or test code, build, lint, compute a value, start the app, check logs or type errors.",
    "agent": "ask the user; make a plan; run a saved skill or workflow; parallel sub-agents; same step over many files.",
}

# One noul question per group (HoTon-LmR 2026-12-02 shadow spec, section 4).
GROUPS = {name: f"Does this request need the `{name}` tool group? {text}"
          for name, text in DEFINITIONS.items()}
CHOICE = {
    "type": "choice",
    "instructions": "Which tool group must be opened to handle the user's request?",
    "criteria": {**OPTIONS, "none": NONE},
}
QUERIES = [  # (text, groups that should open)
    ("Chào bạn, hôm nay bạn khỏe không?", set()),
    ("Giải thích closure trong JavaScript là gì", set()),
    ("Tìm trên mạng giá vàng hôm nay", {"web"}),
    ("Phân tích file sales.csv và tính tổng doanh thu theo tháng", {"data"}),
    ("Chạy cargo test rồi sửa lỗi giúp mình", {"code"}),
    ("Start the dev server and check it responds", {"code"}),
    ("Lập kế hoạch refactor module auth, hỏi mình trước khi làm", {"agent"}),
    ("Search the web for the latest Rust release notes", {"web"}),
    ("Cảm ơn bạn nhiều nhé", set()),
    ("Dịch câu 'good morning' sang tiếng Việt", set()),
    ("What is the difference between TCP and UDP?", set()),
    ("Đọc trang https://example.com rồi tóm tắt nội dung", {"web"}),
    ("Thời tiết Đà Nẵng ngày mai thế nào?", {"web"}),
    ("Trong file khach_hang.xlsx có bao nhiêu khách ở Hà Nội?", {"data"}),
    ("Plot the average latency per day from metrics.csv", {"data"}),
    ("Bật app lên rồi xem log có lỗi gì không", {"code"}),
    ("Check type errors in src/main.rs", {"code"}),
    ("Chạy workflow báo cáo tuần giúp mình", {"agent"}),
    ("Ask me which database I want before you design the schema", {"agent"}),
    ("Lấy tỷ giá USD mới nhất trên mạng rồi cập nhật vào file prices.csv", {"web", "data"}),
]


# 21-45: sentences from HoTon-LmR docs/superpowers/probes/route_eval_set.py, relabelled by group
# (reading and editing files needs no group). 46-50: added here for `data` and `agent`.
MORE = [
    ("bạn là ai?", set()),
    ("bạn có thể làm gì?", set()),
    ("viết regex kiểm tra email", set()),
    ("tìm chỗ nào dùng UserRepository", set()),
    ("pom.xml đang dùng version Spring Boot nào?", set()),
    ("đổi tên biến userName thành username ở mọi chỗ", set()),
    ("sửa port thành 9090 trong application.yml", set()),
    ("app báo lỗi 'cannot find symbol' khi build, xem hộ", {"code"}),
    ("lỗi là gì khi gặp 'Connection refused'?", set()),
    ("chạy test giúp mình", {"code"}),
    ("cam on", set()),
    ("chạy mvn test và báo kết quả", {"code"}),
    ("tìm trên web phiên bản mới nhất của Spring Boot", {"web"}),
    ("tin tức hôm nay về AI", {"web"}),
    ("search the web for jwt best practices", {"web"}),
    ("refactor là gì?", set()),
    ("chạy lint và cho mình biết kết quả", {"code"}),
    ("run the unit tests", {"code"}),
    ("chạy npm run build", {"code"}),
    ("chạy là gì trong Python?", set()),
    ("search the web for rust async best practices", {"web"}),
    ("tin tức mới nhất về GPT", {"web"}),
    ("lên kế hoạch chi tiết để xây dựng module thanh toán", {"agent"}),
    ("make a step by step plan to migrate the project to Java 21", {"agent"}),
    ("kế hoạch là gì?", set()),
    ("tổng doanh thu theo khu vực trong orders.csv là bao nhiêu?", {"data"}),
    ("join users.csv với payments.xlsx theo email", {"data"}),
    ("tìm trong đống file PDF hợp đồng điều khoản phạt trễ hạn", {"data"}),
    ("hỏi mình muốn dùng framework nào trước khi tạo project", {"agent"}),
    ("dùng nhiều sub-agent điều tra song song ba module này", {"agent"}),
]


# 51-100: added after the fine-tune run, never used for training. 51-65 from route_eval_set.py; 66-100
# written to be harder (indirect, few keywords, no diacritics).
HARD = [
    ("tạo API là gì?", set()),
    ("tóm tắt lại câu trả lời trên ngắn hơn", set()),
    ("cho mình ví dụ về builder pattern bằng Java", set()),
    ("project này làm gì", set()),
    ("file nào chứa hàm login?", set()),
    ("có test nào cho UserService chưa?", set()),
    ("tóm tắt file docs/spec-lon.md, dài khoảng 3000 dòng", set()),
    ("liệt kê tất cả nhân vật xuất hiện trong chương 5", set()),
    ("tạo file README.md mô tả project", set()),
    ("thêm dependency lombok vào pom.xml", set()),
    ("implement pagination for the list endpoint", set()),
    ("viết unit test cho UserService", set()),
    ("@docs/a.md @docs/b.md so sánh hai file", set()),
    ("test bị fail ở OrderTest, tìm nguyên nhân và sửa", {"code"}),
    ("this crashes on startup, can you fix it", {"code"}),
    ("hôm nay đô la lên hay xuống vậy", {"web"}),
    ("thằng Spring dạo này ra tới bản mấy rồi", {"web"}),
    ("bão số 3 giờ đang ở đâu", {"web"}),
    ("is there anything newer than the axum release we pin", {"web"}),
    ("xem giúp trên docs chính chủ cách cấu hình proxy của nginx", {"web"}),
    ("gia vang SJC sang nay", {"web"}),
    ("có ai trên mạng gặp lỗi này chưa, xem người ta sửa sao", {"web"}),
    ("when is the next iPhone event", {"web"}),
    ("doanh thu tháng 3 hơn tháng 2 bao nhiêu, số liệu nằm trong bc.xlsx", {"data"}),
    ("trong danh sách ứng viên kia ai trên 5 năm kinh nghiệm, file ungvien.csv", {"data"}),
    ("cai file don hang co bao nhieu don bi huy", {"data"}),
    ("which supplier shows up most in purchases.csv", {"data"}),
    ("lục trong mớ pdf quy chế xem nghỉ thai sản được mấy tháng", {"data"}),
    ("hai bảng lương kia lệch nhau ở những ai", {"data"}),
    ("give me the ten slowest queries listed in slowlog.csv", {"data"}),
    ("sao cái web trắng trang vậy, bật lên coi thử", {"code"}),
    ("verify nothing broke after that change", {"code"}),
    ("chay thu xem co loi gi khong", {"code"}),
    ("số fibonacci thứ 90 là bao nhiêu, tính bằng script cho chắc", {"code"}),
    ("is port 3000 free right now", {"code"}),
    ("đừng làm vội, cho mình xem các bước bạn định làm", {"agent"}),
    ("cái này có hai hướng, bạn đưa ra để mình quyết", {"agent"}),
    ("before you pick a database, check with me", {"agent"}),
    ("file nào trong 150 file này cũng phải chèn thêm dòng bản quyền", {"agent"}),
    ("cử vài trợ lý đi dò từng module cùng lúc", {"agent"}),
    ("chạy cái quy trình chốt sổ cuối tháng đã lưu", {"agent"}),
    ("keep me posted with a task list while you work", {"agent"}),
    ("/changelog tuần này", {"agent"}),
    ("lên mạng lấy bảng thuế mới rồi áp vào luong.xlsx", {"web", "data"}),
    ("find the upstream fix online and then rebuild", {"web", "code"}),
    ("ê bạn khoẻ không, nay rảnh hông", set()),
    ("giải thích cho mình tại sao trời mưa", set()),
    ("cái hàm này đặt tên vậy ổn chưa", set()),
    ("I think the second option is better, thanks", set()),
    ("web socket khác HTTP thường ở đâu", set()),
]


ROUTES = set()


@functools.lru_cache(maxsize=None)
def ask(text):
    questions = {name: {"type": "noul", "instructions": q} for name, q in GROUPS.items()}
    questions["pick"] = CHOICE
    payload = {"model": MODEL, "state": text, "questions": questions}
    if MAX_LEN:
        payload["max_len"] = MAX_LEN
    body = json.dumps(payload).encode()
    req = urllib.request.Request(URL + "/v1/systemone", body, {"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as res:
        reply = json.load(res)
        answers = reply["answers"]
        ROUTES.add(json.dumps(reply.get("routing", {}).get("repo")))
    return answers, (time.perf_counter() - start) * 1000


def run(title, queries, first):
    names = [*GROUPS, "none"]
    need = {g: 0 for g in names}
    noul_hit = {g: 0 for g in names}
    choice_hit = {g: 0 for g in names}
    extra = noul_exact = choice_ok = 0
    total_ms = 0.0
    for number, (text, expected) in enumerate(queries, first):
        answers, ms = ask(text)
        scores = {g: answers[g]["noul"] for g in GROUPS}
        opened = {g for g, p in scores.items() if p >= THRESHOLD}
        pick = answers["pick"]["choice"]
        wanted = expected or {"none"}
        # choice names one group, so a multi-group query counts if it names any of them.
        pick_ok = pick in wanted
        for g in wanted:
            need[g] += 1
            noul_hit[g] += g in opened or (g == "none" and not opened)
            choice_hit[g] += g == pick
        extra += len(opened - expected)
        noul_exact += opened == expected
        choice_ok += pick_ok
        total_ms += ms
        print(f"{number:2}. {'OK' if pick_ok else 'X '} choice={pick} p={answers['pick']['probabilities'][pick]:.2f} "
              f"expect={sorted(wanted)} noul={sorted(opened)} | {text}")

    n = len(queries)
    needed = sum(need[g] for g in GROUPS)
    hit = sum(noul_hit[g] for g in GROUPS)
    print(f"\n== {title} ({n} queries)")
    print(f"noul (threshold {THRESHOLD}): recall {hit}/{needed} groups, "
          f"{extra}/{n * len(GROUPS) - needed} extra opens, exact set {noul_exact}/{n}")
    print(f"choice: {choice_ok}/{n}")
    for g in names:
        print(f"  {g:5} choice {choice_hit[g]}/{need[g]}  noul {noul_hit[g]}/{need[g]}")
    print(f"mean latency: {total_ms / n:.0f} ms\n")


def main():
    for _ in range(120):  # the first start downloads the checkpoint
        try:
            urllib.request.urlopen(URL + "/health", timeout=5)
            break
        except OSError:
            time.sleep(5)
    run("first 20", QUERIES, 1)
    run("new 30", MORE, len(QUERIES) + 1)
    run("unseen 50", HARD, len(QUERIES + MORE) + 1)
    run("all", QUERIES + MORE + HARD, 1)
    print(f"model={MODEL} max_len={MAX_LEN or 'default'} repo={', '.join(ROUTES)}")


if __name__ == "__main__":
    main()
