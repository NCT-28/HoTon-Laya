"""Training sentences for laya_finetune.py, one per line under the groups they should open.

Written by the assistant, not collected from users. The 50 sentences in laya_ask.py are the holdout:
`rows()` drops any training sentence equal or very close to one of them.
"""
import difflib

import laya_ask

NONE = """
chào buổi sáng
hi there
chúc bạn một ngày tốt lành
tạm biệt nhé
cảm ơn, mình hiểu rồi
tuyệt vời, đúng ý mình
ok được rồi
thanks a lot for the help
bạn tên là gì
bạn giúp được những việc gì cho mình
who made you?
OOP là gì
giải thích async await trong Python
Docker khác máy ảo chỗ nào
what is a closure in Swift?
explain how garbage collection works
index trong database hoạt động ra sao
khi nào nên dùng Redis
sự khác nhau giữa let và const
how does HTTPS encryption work?
design pattern observer là gì
big O notation nghĩa là gì
cho ví dụ về đệ quy
viết một hàm đảo chuỗi bằng Go
viết câu lệnh SQL left join là thế nào, giải thích lý thuyết thôi
how do I declare a map in Kotlin?
viết email xin nghỉ phép giúp mình
đặt tên hay cho một app ghi chú
dịch đoạn này sang tiếng Nhật: hẹn gặp lại
translate 'I am learning Rust' into Vietnamese
viết lại câu trả lời trên ngắn gọn hơn
nói rõ hơn ý thứ hai được không
cho thêm một ví dụ nữa
tóm lại là nên chọn cái nào
merge conflict là gì
debug là gì
build tool là gì
lint dùng để làm gì
unit test khác integration test thế nào
workflow trong công ty nên tổ chức ra sao, hỏi ý kiến thôi
what is a CSV file?
file xlsx khác csv ở điểm nào
web scraping là gì
what does a search engine index?
sub-agent là khái niệm gì
đọc file config.toml cho mình
mở file main.py xem nội dung
liệt kê các file trong thư mục src
tìm hàm parseDate được định nghĩa ở đâu
grep chữ FIXME trong toàn bộ code
file nào import thư viện axios
package.json đang khai báo React bản mấy
database url được cấu hình ở file nào
show me the contents of Cargo.toml
find all usages of the Config struct
explain what this module does
giải thích file router.rs
cấu trúc thư mục này gồm những gì
sửa lỗi chính tả trong file CHANGELOG
đổi tên class OrderDto thành OrderResponse
thêm một dòng vào cuối file .env.example
thay timeout thành 30 giây trong settings.json
tạo file LICENSE kiểu MIT
xoá file ghi chú cũ old_notes.md
add a docstring to the connect function
remove the unused import in app.ts
write a helper that slugifies a title into utils.go
refactor hàm calculate cho dễ đọc
thêm trường phone vào model Customer
create a new component called Avatar
update the README with install instructions
dịch file docs/guide.md sang tiếng Anh
tóm tắt file meeting_notes.txt
xem thử tại sao hàm này trả về null
add input validation to the signup form
viết thêm comment cho class PaymentService
copy cấu hình này sang file staging.yml
"""

WEB = """
tra giúp mình giá bitcoin lúc này
google xem hôm nay có sự kiện công nghệ gì
lên mạng tìm hướng dẫn cài Kubernetes mới nhất
tìm tin mới về OpenAI
tin thể thao tối qua
kết quả trận đấu của đội tuyển Việt Nam hôm qua
dự báo thời tiết Hà Nội cuối tuần
trời Sài Gòn chiều nay có mưa không
tỷ giá euro hôm nay bao nhiêu
giá xăng mới nhất
giá cổ phiếu FPT đang là bao nhiêu
phiên bản Node.js LTS hiện tại là gì
React vừa ra bản nào mới nhất, tra giúp
xem trên trang chủ Python bản mới nhất có gì
tìm tài liệu chính thức của Tailwind về dark mode
mở link https://docs.rs/tokio và cho biết có gì
vào https://github.com/rust-lang/rust xem release gần nhất
fetch https://api.github.com and tell me the status
đọc bài viết ở http://blog.example.org/post/12
what's the latest version of PostgreSQL?
find recent news about quantum computing
look up the current price of gold per ounce
search online for how to fix CORS in Axum
google the changelog of Vite
what is the exchange rate of USD to JPY today
check the weather in Tokyo for tomorrow
any security advisories for openssl this week? search it
find the official documentation for the Stripe API
browse the Hacker News front page and summarize
who won the election announced today?
tìm các quán cà phê đang được review tốt trên mạng
tra cứu quy định thuế thu nhập cá nhân mới
lịch nghỉ lễ năm nay công bố chưa, tìm giúp
iPhone mới nhất giá bao nhiêu
có bản vá lỗ hổng nào mới cho nginx không, search xem
so sánh giá VPS các nhà cung cấp hiện nay
xem trang tài liệu của FastAPI nói gì về background task
release notes of the newest Go version
lấy nội dung trang https://news.ycombinator.com
tìm repo github phổ biến về vector database
recent articles about WebAssembly on the web
giá vé máy bay đi Phú Quốc tháng này
check xem website https://example.org còn hoạt động không
dân số thế giới theo số liệu mới nhất trên mạng
find today's headlines about climate
"""

DATA = """
tính trung bình lương theo phòng ban trong nhanvien.csv
file sales_q3.xlsx có bao nhiêu đơn hàng
top 10 sản phẩm bán chạy trong report.csv
đếm số dòng bị trùng email trong contacts.csv
gộp hai file jan.csv và feb.csv theo mã khách
lọc các đơn trên 5 triệu trong donhang.xlsx
so khớp danh sách trong a.xlsx với b.csv
xuất kết quả thống kê ra file excel
nhóm chi phí theo tháng từ chiphi.csv
khách hàng nào mua nhiều nhất trong dữ liệu transactions.csv
tìm trong các file hợp đồng pdf điều khoản bảo mật
trong đống tài liệu docx, chỗ nào nói về chính sách đổi trả
tra trong các báo cáo PDF phần rủi ro tài chính
search all the PDF manuals for the reset procedure
which documents in the folder mention warranty terms?
what is the median order value in orders.xlsx?
count customers per country in clients.csv
sum the refund column in payments.csv
match rows between inventory.csv and suppliers.xlsx
show me the five largest invoices in invoices.xlsx
import data.csv and find null values per column
vẽ biểu đồ doanh số theo quý từ doanhso.xlsx
tỷ lệ huỷ đơn mỗi tuần trong orders.csv
cột tuổi trong survey.csv có giá trị bất thường không
nối bảng students.csv với scores.csv rồi xếp hạng
tổng tồn kho từng kho trong tonkho.xlsx
how many rows in logs_export.csv have status 500?
average response time per endpoint from perf.csv
deduplicate leads.xlsx by phone number
pivot sales.xlsx by region and month
tìm ngữ nghĩa trong tài liệu nội bộ về quy trình nghỉ phép
phân tích bảng chấm công chamcong.xlsx
mỗi nhân viên đi muộn mấy lần theo file attendance.csv
đối chiếu công nợ giữa hai bảng excel
export the joined result to merged.csv
percentage of churned users in users.xlsx
thống kê số lượng theo danh mục trong products.csv
các hoá đơn nào chưa thanh toán trong hoadon.xlsx
group the expenses in budget.csv by category
find the policy about overtime across all these docx files
độ lệch chuẩn của cột giá trong gia.csv
những mã hàng có trong file này nhưng thiếu trong file kia, hai file csv
filter transactions.csv to last quarter and total them
bảng điểm lop10.xlsx ai cao nhất
correlate ad spend and revenue in marketing.csv
"""

CODE = """
chạy pytest rồi cho mình xem kết quả
build lại project xem có lỗi không
khởi động server lên giúp mình
chạy thử script migrate.py
compile thử xem pass chưa
kiểm tra xem app có đang chạy không
restart service rồi theo dõi log
chạy docker compose up
cài dependency bằng pip install
chạy cargo clippy cho mình
format code bằng prettier rồi chạy lại
check lỗi kiểu bằng tsc
tìm định nghĩa symbol bằng lsp
nhảy tới nơi khai báo của trait Handler
chạy benchmark và báo thời gian
tính giúp mình 17 giai thừa bằng cách chạy code
chạy git log xem 5 commit gần nhất
xem cổng 8080 đang bị process nào chiếm
theo dõi log đến khi thấy dòng ready
build bị fail, chạy lại và xem lỗi gì
execute the migration script
start the frontend and verify the page loads
run go vet on the repository
compile the project and report warnings
run the integration suite
install packages with yarn
check which tests are failing right now
tail the server logs until an error appears
launch the app in dev mode
run this snippet and show the output
type-check the whole TypeScript project
find all references of this function using code navigation
is the backend still running? check its status
kill the stuck process and start again
run make release
execute ./deploy.sh in dry run mode
measure how long the binary takes to start
chạy chương trình với tham số --verbose
test thử API local bằng curl
gradle build giúp mình
chạy seed dữ liệu cho database local
xem phiên bản java đang cài trên máy
rà lỗi diagnostics trong file service.ts
run ruff and tell me what it flags
reproduce the crash by running the app
"""

AGENT = """
hỏi mình trước khi chọn thư viện
chỗ nào chưa rõ thì hỏi lại mình
đưa ra vài phương án rồi để mình chọn
hỏi mình muốn deploy ở đâu rồi mới làm
ask me before deleting anything, give me options
confirm with me which environment to target
let me pick between the two approaches
check with me about naming before you continue
lập checklist các bước chuyển sang PostgreSQL
lên kế hoạch triển khai tính năng thanh toán trước đã
vạch ra lộ trình làm từng bước và cập nhật tiến độ
tạo todo list để mình theo dõi
draft a plan before touching any code
break this migration into tracked steps
keep a checklist and tick items as you go
outline the phases of the rewrite and wait for my approval
chạy workflow deploy staging
dùng skill review-code cho nhánh này
thực hiện quy trình đã lưu tên onboarding
gọi workflow tạo báo cáo tháng
run the release workflow
use the saved skill for writing changelogs
execute the nightly-report workflow
apply the security-audit skill here
chia nhiều agent tìm nguyên nhân song song
cho mấy trợ lý phụ khảo sát từng service cùng lúc
spawn helpers to review frontend and backend in parallel
delegate the research of these four libraries to separate sub-agents
điều tra đồng thời ba giả thuyết bằng nhiều agent
làm bước này cho từng file trong thư mục, lần lượt hết 200 file
áp dụng cùng một chỉnh sửa cho mọi file markdown, lặp từng file
tóm tắt từng file một cho tất cả file trong docs
repeat the same header check over every source file
for each of the 80 test files, add the license header
go through every component one by one and apply this rename rule
dịch lần lượt toàn bộ các chương, mỗi file một bản
/deploy production
/review nhánh hiện tại
trước khi làm hãy trình bày kế hoạch cho mình duyệt
mình muốn được chọn kiểu giao diện, đưa lựa chọn ra
plan out the work and ask which part to start with
sắp xếp công việc thành các mốc rồi theo dõi
cần mình quyết định thì dừng lại hỏi
gọi skill tạo test cho module này
for every csv in the folder run the same cleanup step
"""

MULTI = [
    ("tìm giá vật liệu mới nhất trên mạng rồi so với file baogia.xlsx", {"web", "data"}),
    ("lấy tỷ giá hôm nay trên web và quy đổi cột amount trong thu.csv", {"web", "data"}),
    ("look up current tax brackets online and apply them to payroll.xlsx", {"web", "data"}),
    ("search the web for the fix then run the build again", {"web", "code"}),
    ("tra lỗi này trên mạng rồi chạy lại test", {"web", "code"}),
    ("đọc tài liệu ở https://vitejs.dev rồi khởi động dev server theo đó", {"web", "code"}),
    ("lên kế hoạch rồi chạy từng bước migration", {"agent", "code"}),
    ("hỏi mình môi trường nào rồi mới chạy script deploy", {"agent", "code"}),
    ("ask me which test suite, then run it", {"agent", "code"}),
    ("phân tích số liệu trong metrics.csv rồi chạy script vẽ lại", {"data", "code"}),
    ("plan a research on competitors and search the web for each", {"agent", "web"}),
    ("hỏi mình cần cột nào trước khi thống kê file sales.xlsx", {"agent", "data"}),
]


def _close(a, b):
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() > 0.8


def rows():
    """(kept, dropped): training pairs `(text, groups)` without anything close to the holdout."""
    pairs = [(line.strip(), set(groups))
             for block, groups in ((NONE, ()), (WEB, ("web",)), (DATA, ("data",)),
                                   (CODE, ("code",)), (AGENT, ("agent",)))
             for line in block.strip().splitlines()]
    pairs += MULTI
    holdout = [text for text, _ in laya_ask.QUERIES + laya_ask.MORE]
    kept = [p for p in pairs if not any(_close(p[0], h) for h in holdout)]
    return kept, [p[0] for p in pairs if p not in kept]
