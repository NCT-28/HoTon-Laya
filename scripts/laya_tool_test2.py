"""Second tool-level test set, written before laya_tool_data_extra.py, never trained on. By the assistant.

Every label has the same three styles, in order: accented Vietnamese, unaccented Vietnamese, English.
"""

STYLES = ("viet co dau", "viet khong dau", "english")
BY_TOOL = {
    "web_search": ["Giá heo hơi hôm nay được bao nhiêu?", "xem co dot sale nao moi tren shopee khong", "has the new Postgres version been released"],
    "web_fetch": ["Trang https://example.net/tuyen-dung đăng những gì?", "doc giup bai o http://example.net/huong-dan", "pull the text from https://example.net/faq"],
    "deep_research": ["Hãy khảo cứu nhiều nguồn về tác hại của vi nhựa và ghi trích dẫn.", "lam bao cao chuyen sau co dan nguon ve thi truong xe may dien", "write me a thoroughly sourced comparison of CDN providers"],
    "data_import": ["Đưa tệp bangluong.xlsx thành bảng để mình hỏi số liệu.", "nap file tonkho.csv vao truoc da", "load visitors.csv into a table"],
    "data_query": ["Tỉnh nào có nhiều đại lý nhất trong bảng?", "tinh tong tien cac don trong thang 6", "which rep closed the fewest deals in the sheet"],
    "data_write": ["Dựng bảng out_loinhuan từ hai bảng đã nạp.", "xoa cac dong trung trong bang ket qua", "add a status column to out_orders"],
    "data_export": ["Cho mình tải bảng kết quả thành tệp csv.", "ghi out_loinhuan ra file", "save the final table as final.csv"],
    "data_embed": ["Tạo vector cho cột nhận xét để tìm theo ý.", "chuan bi cot mo_ta de so theo nghia", "embed the summary column before semantic matching"],
    "data_match": ["Lọc những góp ý mang ý chê giá đắt.", "tim dong nao co y noi ve giao hang bi vo", "which records are close in meaning to 'forgot my password'"],
    "data_match_join": ["Ghép mọi dòng hàng nhập với mã chuẩn gần nghĩa nhất.", "gan moi cau hoi vao chu de giong nghia nhat trong bang chude", "semantically match each product row to the reference list"],
    "doc_index": ["Đánh chỉ mục các tệp quy trình trong thư mục để tra cứu.", "lap index cho dong tai lieu word moi them", "index the policy PDFs"],
    "doc_search": ["Theo tài liệu, bảo hành màn hình kéo dài bao lâu?", "trong cac van ban noi gi ve phu cap an trua", "find where the agreements mention late fees"],
    "bash": ["Chạy bộ kiểm thử xem có đỏ không.", "build lai roi bao loi cho minh", "run git status and show me"],
    "monitor": ["Chạy lệnh deploy và báo ngay khi thấy chữ success.", "canh log toi khi hien chu ready", "run the importer and watch until it prints finished"],
    "run_project": ["Khởi chạy dự án trên máy mình đi.", "cai thu vien roi bat app len", "start the web app for me"],
    "run_status": ["Ứng dụng đang chạy có in lỗi gì không?", "xem server con song khong", "what do the running app's logs say"],
    "lsp": ["Hàm tinh_thue được gọi từ đâu trong mã nguồn?", "tim noi khai bao struct AppState", "show every usage of the parse_header function"],
    "ask_user_question": ["Bạn đưa vài lựa chọn rồi để mình quyết nhé.", "hoi minh truoc khi chon framework", "ask me which format I want"],
    "update_plan": ["Viết ra danh sách bước và tích dần khi xong.", "lap checklist cho dot nang cap nay", "keep a step list as you work"],
    "skill": ["Dùng skill đã lưu để rà soát bảo mật.", "goi skill viet changelog", "load the saved code review skill"],
    "workflow": ["Cho chạy workflow tổng hợp doanh thu.", "liet ke cac workflow minh chay duoc", "run my backup workflow"],
    "agent": ["Giao một agent phụ đi tìm nguyên nhân lỗi.", "chia nhieu agent kiem tra song song", "send a sub-agent to explore the payment module"],
    "for_each": ["Lần lượt xử lý từng tệp ảnh theo cùng một cách.", "moi file trong thu muc deu tom tat mot doan", "apply that extraction to every file in reports/"],
    "subscribe_topic": ["Bắt đầu theo dõi giá tiêu giúp mình.", "tu nay canh ty gia bang anh", "start monitoring the price of silver"],
    "unsubscribe_topic": ["Dừng theo dõi giá tiêu đi.", "khong canh ty gia bang anh nua", "stop tracking silver"],
    "save_data_point": ["Ghi giá tiêu hôm nay là 150 nghìn vào chủ đề.", "luu so 31500 cho ty gia bang anh", "record 29.4 for the silver topic"],
    "get_data_trend": ["Giá tiêu mình theo dõi đang lên hay xuống?", "xem lich su ty gia bang anh da ghi", "show how silver has trended since we started"],
    "list_tracked_topics": ["Hiện mình đang theo dõi những mục nào?", "ke ra cac chu de dang canh", "which subjects are you tracking"],
    "none": ["Chúc bạn buổi chiều vui vẻ.", "cam on nhe, the la du roi", "sounds great, thanks",
             "Cơ chế quang hợp diễn ra thế nào?", "giai thich giup minh de quy la gi", "what is a binary search tree",
             "Mở tệp setup.py cho mình xem.", "sua dong dau cua file readme", "rename the variable x to count",
             "Dịch câu 'see you tomorrow' sang tiếng Việt.", "viet cho minh mot cau chuc tet", "write a haiku about autumn",
             "Workflow trong phần mềm nghĩa là gì?", "agent la gi trong lap trinh", "what does 'subscribe' mean in pub/sub",
             "Tìm chuỗi 'password' trong các tệp mã.", "tom tat file ghichu.md", "add a license header to app.py",
             "Bạn thấy tên dự án này ổn không?", "noi lai y vua roi cho ro", "why did you suggest that"],
}


def items():
    """`(text, tools, style)`; `none` is the empty set."""
    return [(text, set() if tool == "none" else {tool}, STYLES[i % 3])
            for tool, texts in BY_TOOL.items() for i, text in enumerate(texts)]
