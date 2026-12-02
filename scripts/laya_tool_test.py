"""Tool-level test sentences: written before laya_tool_data.py, never trained on. By the assistant."""

BY_TOOL = {
    "web_search": ["giá cà phê Tây Nguyên hôm nay", "ai vừa đoạt giải Nobel vật lý", "tim xem ban moi nhat cua ubuntu la gi", "any news on the Cloudflare outage"],
    "web_fetch": ["mở https://kernel.org xem bản stable", "doc trang http://vnexpress.net/abc-123 roi tom tat", "what does https://example.com/pricing say about the free tier", "coi giúp nội dung link https://docs.python.org/3/whatsnew"],
    "deep_research": ["nghiên cứu kỹ và so sánh ba nền tảng thanh toán, kèm nguồn", "do a thorough multi-source report on solid state batteries", "tổng hợp từ nhiều nguồn xem nên chọn Kafka hay Pulsar, có trích dẫn", "investigate the EU AI Act in depth and cite where each claim comes from"],
    "data_import": ["nạp file khachhang.csv vào bảng để truy vấn", "load q4.xlsx as a table", "dua file doanhthu.xlsx vao de minh query", "import the two csv exports so we can run SQL on them"],
    "data_query": ["tháng nào bán được nhiều nhất trong bảng sales", "how many orders are over 100 dollars in orders.csv", "tong luong tung phong ban la bao nhieu", "trung bình điểm toán của lớp trong diem.xlsx"],
    "data_write": ["tạo bảng out_top gồm 100 khách mua nhiều nhất", "add a column with the tax to the result table", "sua bang out_report, xoa cac dong am", "build an out_monthly table from the sales data"],
    "data_export": ["xuất bảng kết quả ra csv", "save that table to a file named top.csv", "luu ket qua thanh file csv cho minh", "dump out_report into the project as csv"],
    "data_embed": ["chuẩn bị cột mô tả sản phẩm để so khớp theo nghĩa", "embed the complaint text column", "tao embedding cho cot noi_dung cua bang phan_hoi", "get the title column ready for semantic matching"],
    "data_match": ["tìm những dòng phản hồi có ý phàn nàn về giao hàng chậm", "which rows talk about something like a refund request", "tim cac san pham co mo ta gan nghia voi 'ao khoac chong nuoc'", "find tickets similar in meaning to 'cannot log in'"],
    "data_match_join": ["ghép từng sản phẩm của nhà cung cấp với mã gần nghĩa nhất trong danh mục chuẩn", "map every expense line to the closest category in categories.csv by meaning", "voi moi dong trong bang A tim dong giong nghia nhat o bang B", "match all job titles to the standard title list semantically"],
    "doc_index": ["lập chỉ mục cho toàn bộ pdf trong thư mục hợp đồng", "index the docx files so we can search them", "doc het cac file pdf vao index tim kiem", "build a searchable index of the manuals"],
    "doc_search": ["trong tài liệu quy chế, thời gian thử việc là bao lâu", "which page of the manuals explains factory reset", "tim trong cac hop dong doan noi ve boi thuong", "what do our policy documents say about remote work"],
    "bash": ["chạy cargo test xem sao", "git status giùm mình", "tinh 2 mu 100 bang lenh", "run the build and show me errors"],
    "monitor": ["chạy server và đợi tới khi in ra 'listening' thì báo", "watch the test run until it prints FAILED or 5 minutes pass", "theo doi qua trinh build den khi xong", "run the script and tell me as soon as 'done' shows up"],
    "run_project": ["khởi động app lên giúp mình", "install the dependencies of this project on my machine", "bat dev server len", "launch the application so I can open it in the browser"],
    "run_status": ["app còn chạy không, log nói gì", "what is the running server printing", "xem trang thai app dang chay", "did the app I started crash"],
    "lsp": ["hàm validate_token được gọi ở những chỗ nào trong code Rust", "go to the definition of UserStore", "file auth.ts co loi kieu nao khong", "find every reference to the Session trait"],
    "ask_user_question": ["cho mình chọn giữa REST và gRPC", "ask me which region to use before continuing", "co 3 cach, hoi minh muon cach nao", "check with me whether to keep backward compatibility"],
    "update_plan": ["liệt kê các bước cần làm rồi đánh dấu dần", "make a checklist for this refactor", "lap ke hoach tung buoc cho minh theo doi", "plan the work as tracked steps"],
    "skill": ["dùng skill viết commit message", "load the saved debugging procedure", "chay skill kiem tra bao mat", "apply the code-review skill"],
    "workflow": ["chạy workflow gửi báo cáo ngày", "which workflows can I run", "kich hoat quy trinh deploy da luu", "run the data-sync workflow"],
    "agent": ["nhờ vài agent con điều tra song song hai lỗi này", "delegate the investigation of the flaky test to a sub-agent", "chia viec cho nhieu tro ly cung tim hieu", "have a helper run the whole test suite and report back"],
    "for_each": ["với mỗi file .md hãy tóm tắt một dòng", "run the same extraction over every pdf in the folder", "ap dung lenh nay cho tung file trong src", "process all 90 invoices one at a time with the same step"],
    "subscribe_topic": ["theo dõi giá vàng mỗi ngày cho mình", "start tracking the bitcoin price", "tu gio theo doi so sao github cua repo nay", "keep an eye on the USD rate over time"],
    "unsubscribe_topic": ["ngừng theo dõi giá vàng", "stop tracking the bitcoin price", "bo theo doi chu de ty gia di", "I no longer need that topic monitored"],
    "save_data_point": ["ghi lại giá vàng hôm nay là 82 triệu vào chủ đề đang theo dõi", "record 4.2k stars for the repo topic", "luu so lieu hom nay: ty gia 25400", "log today's value of 71 kg to my weight topic"],
    "get_data_trend": ["xu hướng giá vàng bạn theo dõi mấy tuần nay thế nào", "show the history of the bitcoin topic", "chu de can nang cua minh tang hay giam", "how has the tracked exchange rate moved this month"],
    "list_tracked_topics": ["mình đang theo dõi những chủ đề nào", "list everything you are tracking", "co bao nhieu muc dang duoc theo doi", "what topics am I subscribed to"],
    "none": ["chào bạn buổi tối", "xe điện hoạt động như thế nào", "explain what a hash map is", "đọc file go.mod cho mình", "sửa tên biến tmp thành buffer", "cam on ban nhieu", "web server là gì", "database index dùng để làm gì", "write a poem about rain", "dịch 'thank you' sang tiếng Hàn", "tóm tắt file notes.md", "git rebase khác merge ra sao", "theo dõi là gì trong marketing", "plan nghĩa là gì", "add a comment to main.py", "tìm chữ TODO trong thư mục src", "is Python slower than Go", "cai cau tra loi truoc noi lai ngan gon hon", "tạo file .editorconfig", "what do you think about tabs vs spaces"],
}
MULTI = [
    ("tra giá thép trên mạng rồi so với bảng baogia.csv", {"web_search", "data_query"}),
    ("nạp sales.csv rồi tính tổng theo tháng", {"data_import", "data_query"}),
    ("tính xong thì xuất ra file csv luôn, tính tổng theo vùng", {"data_query", "data_export"}),
    ("search for the fix online then run the tests again", {"web_search", "bash"}),
    ("hỏi mình môi trường nào rồi mới khởi động app", {"ask_user_question", "run_project"}),
    ("lên checklist rồi chạy workflow release", {"update_plan", "workflow"}),
]


def items():
    """`(text, tools)` pairs; `none` is the empty set."""
    pairs = [(text, set() if tool == "none" else {tool}) for tool, texts in BY_TOOL.items() for text in texts]
    return pairs + MULTI
