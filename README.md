# oraclecx-lab — Optimal oracle complexity across dimensions, exact toy census

Mô hình đồ chơi tự định nghĩa tường minh, lấy cảm hứng từ abstract của
*Optimal Oracle Complexity across All Dimensions with Quadratic Work per
Iteration* (Mark Obozov, Alexander Gasnikov; arXiv:2612.37288, nộp
22/12/2026). **Chỉ đọc abstract** — lab này không tái lập chứng minh
cận dưới khối lồng nhau, cutting-plane O(n²) phép toán/vòng hay cận
scalar-work của tác giả; mọi định nghĩa dưới đây là của lab, và chỗ
nào kết quả khác khẳng định trong abstract thì khác biệt nằm ở định
nghĩa, không phải bác bỏ bài báo.

## Mô hình

Abstract đặt `K = D√(L/δ)` cho hàm lồi trơn L, điểm tối ưu cách điểm
đầu tối đa D, sai số đích δ, và khẳng định cận khớp cấp
`1 + n·log(1 + K/n)` truy vấn; lồi mạnh μ thì chiều hiệu dụng thành
`min{n, √(L/μ)}`. Lab kiểm các cấp này bằng mô hình exact:

- **Census công thức cấp** (float, log₂, hằng số 1): so
  `1 + n·log₂(1 + K/n)` với accelerated first-order cấp K và GD cấp K²;
  bản lồi mạnh của lab `1 + d·log₂(1 + Λ/d)`, `d = min{n, √κ}`.
- **Chuỗi bậc hai (chain quadratic)** `f(x) = ½xᵀAx − x₁`,
  A = tridiag(2, −1), mọi thứ `Fraction` exact: gradient tại điểm
  support k chỉ lộ thêm tối đa một tọa độ (mô hình zero-respecting),
  gap tối ưu với support k tính exact, GD bước 1/4 exact, và
  conjugate gradient exact.
- **Bậc hai đường chéo** phổ [1, κ]: hệ số lỗi GD bước tối ưu so đa
  thức Chebyshev tối ưu trên khoảng phổ (float).
- **Nhận diện điểm tối ưu ẩn trên lưới** bằng DP cây quyết định tối
  ưu exact (worst-case + kỳ vọng `Fraction`): oracle giá trị |x−a|,
  giá trị bậc hai (x−a)², dấu sign, vector dấu, gradient exact của
  ½‖x−a‖², ở 1D và 2D.
- **Cutting plane 2D exact**: đa giác `Fraction`, truy vấn tâm đỉnh,
  cắt nửa mặt phẳng gradient của ½‖x−a‖², diện tích shoelace exact,
  đo độ phình bit của đỉnh; mô hình đếm phép toán LP liệt kê đỉnh
  C(m,n)·m·n so cập nhật ellipsoid n²; tỉ số thể tích ellipsoid exact
  theo công thức.
- **Cắt nhiễu**: oracle dấu lật với xác suất p, bisection depth 10,
  mỗi nút majority-of-r, xác suất thành công `Fraction` exact.
- **Chứng chỉ**: cận dưới max-linearization exact của các cắt GD 1D
  trên hộp [−1,1], so gap chứng chỉ với gap thật.

Thư viện chuẩn thuần. Chạy test: `python3 -m unittest discover -s tests`
(28 test, ~1 giây). Benchmark 8 bảng: `python3 -m benchmarks.bench`
(~9 giây).

## Phát hiện chính (benchmark 8 bảng)

- **Cận cutting-plane chỉ thắng accelerated khi n < K, và thắng GD
  gần như luôn**: `1 + n·log₂(1 + K/n)` tăng đơn điệu theo n, tại
  n = K nó bằng đúng K+1 (thua accelerated K một đơn vị), crossover
  n* = 252 khi K = 256 và 4.092 khi K = 4.096 — tức n* ≈ K − 4 ở
  thang này. Nhưng ở n = K/10 cận chỉ ~0,35K (K = 4.096: 1.417 so
  4.096) và GD là K² = 16,7 triệu: vùng thắng thật của cutting-plane
  là chiều thấp so độ chính xác, không phải mọi chiều — đúng tinh
  thần "across all dimensions" của abstract, nhưng hằng số 1/log₂
  của lab đặt crossover ngay tại n ≈ K.
- **Chiều hiệu dụng lồi mạnh bão hòa cứng**: với Λ = 40, κ = 256
  (√κ = 16) cận lab phẳng 29,9 từ n = 16 tới n = 1.024; κ = 65.536
  phẳng 54,6 từ n = 256. Trong khi accelerated lồi mạnh cấp
  √κ·log₂(1/ε) ở ε = 2⁻⁴⁰ là 640 (κ = 256) tới 10.240 (κ = 65.536)
  — chênh hơn một bậc độ lớn, vì cận lab chỉ trả log cho độ chính
  xác còn first-order trả √κ nhân log.
- **Chuỗi bậc hai: GD trả n², CG trả n, zero-respecting trả gap
  không tắt**: gap ban đầu → 0,5 khi n lớn; GD tới δ = 10⁻⁴ cần
  38/115/373 vòng ở n = 4/8/16 (tỉ lệ ~n²), CG exact kết thúc đúng
  n vòng mọi n tới 64. Nhưng thuật toán zero-respecting sau k truy
  vấn chỉ chạm k tọa độ và gap support tối ưu còn 0,026 ở n = 16,
  k = 8 và 0,0075 ở n = 64, k = 32 — nửa số truy vấn vẫn để lại gap
  cỡ 1/n, không phải δ tùy ý: đây là cơ chế cận dưới kiểu chuỗi mà
  first-order không thoát được, còn cutting-plane/CG thoát vì dùng
  thông tin toàn cục của gradient.
- **Chebyshev thắng GD theo √κ, không hơn**: κ = 4.096, ε = 10⁻⁸:
  GD 37.726 vòng, Chebyshev 612, tỉ lệ 61,6 ≈ √κ = 64; κ = 16 tỉ lệ
  chỉ 3,9. Acceleration mua đúng một căn bậc hai, nên khi κ lớn
  first-order vẫn thua cấp log của cutting-plane ở chiều thấp.
- **Oracle giá trị exact mạnh bất ngờ ở 1D, yếu đi ở 2D**: trên lưới
  đối xứng m = 33 điểm, một truy vấn giá trị |x−a| hoặc (x−a)² tại
  biên nhận diện a ngay (worst = kỳ vọng = 1), trong khi oracle dấu
  cần worst 5, kỳ vọng 124/33 ≈ 3,76. Ở 2D lưới 5×5 (25 ứng viên)
  giá trị L1/L2² và vector dấu đều cần worst 2 (kỳ vọng 1,92/1,76/
  1,84), chỉ gradient exact vẫn 1 truy vấn mọi chiều. Hai giá trị
  bậc hai ở hai điểm phân biệt cũng khôi phục a exact bằng một phép
  chia. "Exact value queries" trong abstract vì thế không phải oracle
  yếu: ở 1D nó ngang gradient, và sức mạnh của nó là chuyện hình học
  truy vấn biên, không phải số truy vấn.
- **Cutting plane exact: diện tích co nhanh nhưng bit phình cấp số
  nhân**: đa giác 2D diện tích 4 → 2 → 1,27 → 0,60 → … → 0,0085 sau
  10 cắt (a = (1/3, −1/5)), điểm tối ưu luôn nằm trong. Nhưng đỉnh
  `Fraction` phình bit tối đa 1 → 3 → 18 → 57 → 206 → 687 → 2.268 →
  6.848 → 21.272 → 73.558 sau 10 bước, nhân ~3,3 lần mỗi bước:
  truy vấn tâm đỉnh exact tự nó phá vỡ mọi ngân sách scalar-work —
  O(n²) phép toán/vòng của abstract chỉ có nghĩa cùng một mô hình
  số học hữu hạn/rounding, không phải số hữu tỉ exact. Đếm phép
  toán mô hình cũng cho thấy vì sao cần thuật toán khéo: liệt kê
  đỉnh LP ngây thơ C(m,n)·m·n ở n = 10, m = 40 là 3,4×10¹¹ phép so
  cập nhật ellipsoid 100 phép/vòng; tỉ số thể tích ellipsoid tiến
  về e^(−1/2) ≈ 0,607 (n = 50: 0,610), tức ~2 truy vấn cho mỗi
  e-fold thể tích bất kể n lớn.
- **Nhiễu cắt đắt theo p, và majority không cứu được p gần 1/2**:
  bisection depth 10 thành công 0,349 ở p = 0,1 không lặp, cần
  majority r = 9 (90 truy vấn) để đạt ≥ 0,99; p = 0,25 cần r = 33
  (330 truy vấn); p = 0,4, r = 25 vẫn chỉ thành công 0,188 và không
  r ≤ 201 nào đạt 0,99 trong census. Cắt nhiễu biến log thành
  log × (1/(1−2p)²)-ish và sụp hẳn khi p → 1/2.
- **Chứng chỉ cắt tụt hậu gap thật**: GD 1D κ = 4, gap thật giảm
  0,070 → 2,2×10⁻⁴ sau 10 bước nhưng gap chứng chỉ từ max
  linearization chỉ 0,0031 (tỉ lệ 13,8), sau 30 bước tỉ lệ 3.735 —
  chứng chỉ đúng nhưng ngày càng bi quan tương đối vì các cắt cũ
  yếu dần; κ = 64 tỉ lệ chỉ 3,1 sau 30 bước vì GD tự nó chậm.
  Công thức scalar-work feasibility `n²ℓ·min{n,ℓ}` của abstract ở
  n = 20, ℓ = 40 cho 32.000, trong khi mô hình ellipsoid của lab
  (~2nℓ truy vấn × n² phép) cho 640.000 — chênh đúng hệ số n khi
  ℓ > n, khớp dạng min{n,ℓ} chứ không phải n.

## Giới hạn

Chỉ đọc abstract; không tái lập chứng minh/chuẩn hằng số của tác giả.
Census công thức dùng log₂ và hằng số 1 tự chọn nên crossover n ≈ K
là tính chất của hằng số lab, không phải của bài báo. Chuỗi bậc hai
và lưới nhận diện là mô hình đồ chơi: hàm thật không phải bậc hai
(CG kết thúc n bước là đặc quyền bậc hai), oracle giá trị tại biên
lưới mạnh hơn oracle giá trị trong miền liên tục có nhiễu/rounding.
Cutting plane chỉ 2D tâm đỉnh, không phải thuật toán O(n²) của tác
giả; độ phình bit là của truy vấn tâm exact, thuật toán thật dùng
rounding. Majority bisection giả định lật độc lập cùng p mọi nút.

## English summary

Exact toy census inspired by the abstract of arXiv:2612.37288
(optimal oracle complexity, `1 + n log(1 + K/n)` queries). With
log₂/constant-1 lab constants the cutting-plane rate beats accelerated
first-order only for n < K (crossover n* ≈ K − 4) but crushes GD's K²;
strong convexity saturates at effective dimension √κ. On an exact
rational chain quadratic GD needs ~n² iterations to δ=10⁻⁴, CG exactly
n, and zero-respecting methods keep Ω(1/n) gap after n/2 queries.
Chebyshev beats GD by ~√κ. One exact value query at a grid endpoint
identifies a 1D minimizer (sign oracle needs log), but 2D value/sign
both need 2 queries while exact gradient needs 1. Exact 2D cutting
planes shrink area 4 → 0.0085 in 10 cuts yet vertex bit-length grows
~3.3× per step (73,558 bits), so quadratic scalar work needs finite
arithmetic. Noisy sign cuts need majority r=9/33 at flip p=0.1/0.25 for
99% depth-10 bisection and fail at p=0.4. Linearization certificates
lag the true GD gap by a growing factor (3,735× at κ=4, t=30).

## Nguồn

- Mark Obozov, Alexander Gasnikov, *Optimal Oracle Complexity across
  All Dimensions with Quadratic Work per Iteration*,
  arXiv:2612.37288v1 (nộp 22/12/2026), https://arxiv.org/abs/2612.37288v1
  — chỉ đọc abstract.
