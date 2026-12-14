# Báo cáo thực nghiệm cắt tỉa (ablation) A2-pix

29/11/2026 · bản Claude Docs: https://claude.ai/artifact/LfQ1TiiJUqchBU92HxPpDb

## 1. Thiết lập thực nghiệm chung

Mọi biến thể chỉ khác mô hình chính A2-pix đúng một yếu tố; dữ liệu, split, augmentation, tối ưu và cách chọn checkpoint giữ nguyên, nên chênh lệch kết quả đến từ yếu tố được thay đổi.

**Mô hình gốc A2-pix.** DINOv3 ViT-L/16 đóng băng, LoRA r = 8 (α = 8) trên qkv / proj / fc1 / fc2 của cả 24 block, head ảnh z = Linear(GAP), head patch s = Linear(token), loss L = BCE(z, y) + L\_pix (λ = 1). Tham số train 3.147.778.

**Dữ liệu huấn luyện.** Nhánh B-Free `SD2.1_inpainted_samecat_origBG`, ghép cặp với ảnh COCO real cùng ID, theo đúng giao thức GSD-P2: 2.000 ID validation, 3 virtual epoch × 12.600 cặp (mỗi cặp dùng một lần, 9.450 bước, batch 4 cặp). Augmentation blur và JPEG (mỗi phép p = 0,5) áp giống nhau cho cả cặp. Checkpoint chọn theo val\_loss = 0,5·CE native + 0,5·CE processed. Seed 42, một GPU T4.

**Benchmark đánh giá.**

| Benchmark | Nội dung | Vai trò |
| --- | --- | --- |
| B-Free valid | 10.304 ID × (1 real + 6 nhánh fake): selfcond, selfcond\_origBG, samecat, samecat\_origBG, diffcat, diffcat\_origBG; ảnh 512 PNG | Gần miền train; 5 nhánh chưa thấy lúc train; nhánh khó nhất là selfcond\_origBG |
| Tiny-GenImage | 7.000 ảnh (7 generator × 500 real + 500 fake), 8 case: native, fake JPEG96, all JPEG90/80, resize 256/560, blur σ = 1, resize256 + JPEG96 | Hoàn toàn ngoài miền (ảnh sinh toàn phần, real ImageNet) và độ bền với biến đổi ảnh |

**Chỉ số.**

- Phân loại: AUC (khả năng xếp hạng, không phụ thuộc ngưỡng) và balanced accuracy (BA) ở ngưỡng 0,5. "Macro" = trung bình 6 nhánh B-Free.
- Hiệu chỉnh ngưỡng (FPR5): chấp nhận 5 % ảnh real bị báo nhầm là fake (FPR = 5 %), tức τ = phân vị 95 % điểm z của ảnh real trên validation; chỉ dùng ảnh real, không dùng ảnh fake của miền test.
- Định vị: trên ảnh fake của 3 nhánh origBG (10.158 ảnh / nhánh), AUC patch (patch trong mask so với nền) và IoU@0 trên lưới 32 × 32 (patch dự đoán s > 0 so với patch có mask ≥ 50 %).
- Kiểm định: paired bootstrap trên cùng ảnh test (Tiny phân tầng theo nhãn; B-Free lấy mẫu theo coco\_id), báo ΔAUC kèm khoảng tin cậy 95 %.

**Giới hạn chung.** Mỗi cấu hình mới chạy một seed; bootstrap chỉ phản ánh dao động do mẫu test, chưa phản ánh dao động do huấn luyện.

## 2. Đóng góp từng thành phần kiến trúc

LoRA là thành phần quyết định (+0,12 AUC macro trên B-Free); DINOv3 là nguồn chính của độ bền với resize/JPEG; head patch kèm MIL (PatchHead + LSE + L\_neg) không giúp và còn làm giảm AUC. Nhóm này dùng cùng dữ liệu và cùng giao thức với GSD-P2.

| Mô hình | Backbone | Tinh chỉnh | Head / loss | Tham số train | B-Free macro BA / AUC | selfcond\_origBG AUC | Tiny native BA / AUC | Tiny resize256 AUC |
| --- | --- | --- | --- | --: | --: | --: | --: | --: |
| GSD-P2 (baseline) | CLIP ViT-L/14 | Full FT | GSD, CE | \~300M | 91,2 / 0,991 | 0,955 | 81,3 / 0,978 | 0,870 |
| A1 | DINOv3 ViT-L/16 | Đóng băng | GAP + Linear, BCE | 1.025 | 80,3 / 0,871 | 0,601 | 84,9 / 0,921 | 0,933 |
| A3 | DINOv3 ViT-L/16 | Đóng băng | PatchHead + LSE + L\_neg + GAP phụ | 0,28M | 79,1 / 0,864 | 0,598 | 80,1 / 0,859 | 0,886 |
| A2-CLIP | CLIP ViT-L/14 | LoRA r8 | GAP + Linear, BCE | 3,54M | 92,5 / **0,996** | **0,982** | 86,3 / **0,990** | 0,908 |
| A2 | DINOv3 ViT-L/16 | LoRA r8 | GAP + Linear, BCE | 3,15M | 94,7 / 0,992 | 0,952 | 88,1 / 0,986 | **0,974** |
| C3 | DINOv3 ViT-L/16 | LoRA r8 | PatchHead + LSE + L\_neg | 3,42M | 94,7 / 0,987 | 0,923 | 89,9 / 0,976 | 0,970 |
| CAPD | DINOv3 ViT-L/16 | LoRA r8 | PatchHead + LSE + L\_neg + GAP phụ | 3,42M | **94,9** / 0,988 | 0,932 | **90,3** / 0,985 | 0,971 |

**Hiệu ứng từng thành phần (paired bootstrap, ΔAUC khi thêm thành phần).**

| Thay đổi | Cặp | B-Free macro | selfcond\_origBG | Tiny native | Tiny resize256 |
| --- | --- | --: | --: | --: | --: |
| + LoRA (head GAP) | A1 → A2 | **+0,121** | **+0,351** | **+0,066** | +0,041 |
| + LoRA (head CAPD) | A3 → CAPD | **+0,124** | **+0,334** | **+0,126** | **+0,085** |
| DINOv3 thay CLIP | A2-CLIP → A2 | −0,005 | −0,030 | −0,004 | **+0,066** |
| Head patch + MIL thay GAP (có LoRA) | A2 → C3 | −0,005 | −0,029 | −0,011 | −0,004 |
| Head patch + MIL thay GAP (đóng băng) | A1 → A3 | −0,007 | −0,003 | −0,062 | −0,047 |
| + nhánh GAP phụ | C3 → CAPD | +0,002 | +0,009 | +0,010 | +0,000 |

Mọi Δ trong bảng có p < 0,001, trừ A2 → C3 ở resize256 (p = 0,002), A1 → A3 ở selfcond\_origBG (p = 0,08) và C3 → CAPD ở resize256 (p = 0,56).

**Nhận xét.**

1. **LoRA:** không có LoRA, đặc trưng DINOv3 gốc chỉ đạt AUC 0,87 trên B-Free và gần như đoán bừa ở selfcond\_origBG (0,60). Thêm LoRA (3,15M tham số, khoảng 1 % backbone) nâng lên 0,99.
2. **LoRA so với fine-tune toàn bộ** (cùng CLIP): A2-CLIP hơn GSD-P2 ở mọi benchmark với ít hơn khoảng 85 lần tham số train (Tiny resize256 0,908 so với 0,870).
3. **DINOv3 so với CLIP:** trên ảnh sạch CLIP nhỉnh hơn (≤ 0,03 AUC); khi ảnh bị resize hoặc nén, DINOv3 bền hơn rõ (+0,066 ở resize256, +0,075 ở resize256 + JPEG96). Vì mục tiêu là ảnh ngoài đời thực thường đã qua xử lý, chọn DINOv3.
4. **Head patch + MIL:** làm giảm AUC có ý nghĩa so với GAP + Linear, và khi có LoRA còn gây hiện tượng dồn điểm về cột biên (BA khi bỏ hàng/cột cuối = 50). Vì vậy mô hình đề xuất giữ head phân loại đơn giản (A2) và thay MIL bằng giám sát patch trực tiếp L\_pix (mục 3).

## 3. Ảnh hưởng của loss định vị L\_pix

Thêm head patch tuyến tính và L\_pix vào A2 (chỉ +1.025 tham số) vừa cho định vị gần khớp mask (IoU 0,95 trên kiểu dữ liệu train), vừa cải thiện phân loại: B-Free macro BA 94,7 → 96,6, nhánh khó selfcond\_origBG +9,2 BA.

|  | A2 | **A2-pix** | ΔAUC (bootstrap, CI 95 %) |
| --- | --: | --: | --: |
| Tham số train | 3.146.753 | 3.147.778 |  |
| B-Free macro BA / AUC | 94,7 / 0,992 | **96,6 / 0,996** | +0,0043 \[0,0040; 0,0046\] |
| selfcond BA / AUC | 94,3 / 0,997 | **96,0 / 0,9985** | +0,0011 |
| selfcond\_origBG BA / AUC | 75,0 / 0,952 | **84,2 / 0,977** | **+0,0245** \[0,0228; 0,0263\] |
| Tiny native BA / AUC | 88,1 / 0,986 | **90,3 / 0,988** | +0,0017 \[0,0007; 0,0027\] |
| Tiny JPEG80 BA / AUC | 86,9 / 0,982 | **90,1 / 0,986** | +0,0041 \[0,0026; 0,0054\] |
| Tiny resize256 BA / AUC | 80,8 / **0,974** | **81,8** / 0,971 | −0,0025 \[−0,0039; −0,0012\] |
| Tiny resize256 + JPEG96 BA / AUC | 80,6 / **0,971** | **82,3** / 0,968 | −0,0032 \[−0,0047; −0,0016\] |

**Định vị trên toàn bộ B-Free valid (AUC patch trung bình, IoU@0).**

| Nhánh | Thấy lúc train? | A2 (20 ảnh, trung vị AUC) | A2-pix AUC (trung vị) | A2-pix IoU@0 | % ảnh AUC > 0,5 |
| --- | --- | --: | --: | --: | --: |
| samecat\_origBG | Có | 0,92 | 0,999 (1,000) | 0,95 | 100 |
| selfcond\_origBG | Không | 0,41 | 0,979 (0,999) | 0,66 | 99,5 |
| diffcat\_origBG | Không | – | 0,905 (0,954) | 0,64 | 97,7 |

**Nhận xét.**

1. **Không có L\_pix, điểm patch phản ánh quyết định toàn ảnh, không phải vùng bị sửa.** Với A2, nền của ảnh fake có pixel giống hệt ảnh real nhưng điểm đổi dấu (−6,6 → +9,4): thông tin "ảnh fake" được attention lan ra khắp token. L\_pix gán nhãn 0 cho chính các patch nền đó, buộc model giữ tính cục bộ: nền ảnh fake trở về −7,0, gần ảnh real (−10,1), trong khi vùng sửa +7,3.
2. **Định vị tổng quát sang nhánh chưa thấy:** selfcond\_origBG AUC 0,98, diffcat\_origBG 0,91. IoU diffcat thấp một phần do ground truth: nhánh này đổi cả pixel ngoài mask (vùng hình chữ nhật bao quanh vật), và heatmap khoanh đúng vùng đó.
3. **Giám sát cục bộ giúp cả phân loại:** cải thiện lớn nhất rơi đúng vào nhánh mà vùng sửa nhỏ và tinh nhất (selfcond\_origBG +0,025 AUC). Đánh đổi duy nhất là resize256 trên Tiny (−0,003 AUC, có ý nghĩa nhưng nhỏ).
4. **So với MIL (CAPD):** cùng mục đích là định vị, nhưng MIL chỉ dùng nhãn ảnh và dồn điểm về biên (AUC patch trung vị 0,53), còn L\_pix dùng mask và đạt 1,00. A2-pix hơn CAPD +0,0075 AUC macro B-Free (p < 0,001).

## 4. Kích thước backbone DINOv3

Trong miền, ViT-B/16 gần bằng ViT-L/16 (cùng AUC macro 0,9958 trên B-Free); ngoài miền và khi ảnh bị biến đổi, kết quả phụ thuộc mạnh vào kích thước (Tiny resize256 AUC 0,971 → 0,907 → 0,776). Khả năng định vị gần như không phụ thuộc kích thước. Chỉ đổi backbone, giữ LoRA r = 8 trên mọi block.

|  | **ViT-L/16** | ViT-B/16 | ViT-S/16 |
| --- | --: | --: | --: |
| Số block × chiều token | 24 × 1024 | 12 × 768 | 12 × 384 |
| Tham số backbone / train | 300M / 3,15M | 86M / 1,18M | 21M / 0,59M |
| Thời gian train T4 (VE tốt nhất) | \~6,8 h (VE2) | 2,90 h (VE2) | 2,56 h (VE3) |
| B-Free macro AUC | **0,9958** | **0,9958** | 0,9896 |
| B-Free macro BA @0,5 → @FPR5 | **96,6 → 97,7** | 93,8 → 96,9 | 93,6 → 93,9 |
| selfcond BA / AUC | **96,0 / 0,9985** | 82,3 / 0,992 | 82,2 / 0,973 |
| selfcond\_origBG AUC | 0,977 | **0,984** | 0,970 |
| Real recall B-Free / Tiny @0,5 | 99,8 / 99,7 | 99,8 / 98,9 | 98,5 / 85,0 |
| Tiny native BA / AUC | **90,3 / 0,988** | 82,0 / 0,956 | 81,3 / 0,886 |
| Tiny JPEG80 AUC | **0,986** | 0,928 | 0,814 |
| Tiny resize256 AUC | **0,971** | 0,907 | 0,776 |
| Định vị samecat\_origBG AUC / IoU | **0,999 / 0,948** | 0,997 / 0,904 | 0,996 / 0,892 |
| Định vị selfcond\_origBG AUC / IoU | 0,979 / 0,661 | **0,984 / 0,726** | 0,979 / 0,706 |

**Nhận xét.**

1. **Trong miền:** ViT-B xếp hạng bằng ViT-L; BA ở ngưỡng 0,5 thấp hơn 2,8 điểm chủ yếu do lệch ngưỡng ở nhánh sinh toàn phần selfcond (AUC 0,992 nhưng fake recall 65 %).
2. **Ngoài miền:** AUC Tiny giảm đều theo kích thước và giảm mạnh hơn khi ảnh bị nén hoặc resize. ViT-B thua GSD-P2 ở Tiny native (0,956 so với 0,978) nhưng vẫn hơn ở resize256 (0,907 so với 0,870); ViT-S thua GSD-P2 ở mọi case Tiny.
3. **ViT-S chấm nhầm ảnh real ngoài miền:** real recall Tiny chỉ 85 % và ngưỡng hiệu chỉnh không chuyển được sang Tiny (BA 81,3 → 81,1), tức đặc trưng nhỏ nhạy với khác biệt miền ảnh real (ImageNet JPEG so với COCO PNG).
4. **Định vị:** AUC patch 0,996–0,999 ở cả ba kích thước; ViT-B/S còn cao hơn ViT-L ở selfcond\_origBG. Khả năng định vị đến từ giám sát L\_pix hơn là từ dung lượng backbone.
5. **Lựa chọn:** giữ ViT-L làm mô hình chính vì mục tiêu là tổng quát và bền ngoài miền; ViT-B là phương án nhẹ (backbone nhỏ hơn 3,5 lần, train 2,9 h) khi chỉ cần trong miền và định vị. Lưu ý: ViT-S đạt tốt nhất ở VE3 khi val\_loss vẫn đang giảm, nên có thể chưa hội tụ với LR giữ như ViT-L.

## 5. Rank LoRA (r = 4 / 8 / 16)

A2-pix gần như không nhạy với rank: mọi chênh AUC ≤ 0,005 và BA sau hiệu chỉnh ngưỡng cách nhau ≤ 0,4 điểm. Riêng định vị tăng đều theo rank trên kiểu dữ liệu train. Đặt α = r để hệ số α/r = 1 không đổi, tức chỉ thay đổi số hướng được phép chỉnh.

|  | r = 4 | **r = 8 (chính)** | r = 16 |
| --- | --: | --: | --: |
| Tham số train | 1.574.914 | 3.147.778 | 6.293.506 |
| Thời gian train T4 | 6,84 h | \~6,8 h | 7,15 h |
| val\_loss (VE2) | 0,0115 | 0,0132 | **0,0072** |
| B-Free macro BA / AUC | **96,63** / 0,9950 | 96,61 / 0,9958 | 95,77 / **0,9962** |
| selfcond BA / AUC | **97,5 / 0,9989** | 96,0 / 0,9985 | 92,5 / 0,9977 |
| selfcond\_origBG BA / AUC | 82,8 / 0,971 | **84,2** / 0,977 | 82,8 / **0,979** |
| Tiny native BA / AUC | **91,7** / 0,991 | 90,3 / 0,988 | 89,1 / **0,992** |
| Tiny JPEG80 BA / AUC | **90,5** / 0,988 | 90,1 / 0,986 | 89,7 / **0,991** |
| Tiny resize256 BA / AUC | **83,9** / 0,972 | 81,8 / 0,971 | 81,1 / **0,975** |
| Tiny 8 case: BA trung bình (độ lệch chuẩn) | **89,6** (3,3) | 88,5 (3,7) | 87,5 (3,6) |
| τ (FPR5) | −5,37 | −5,40 | −5,78 |
| B-Free macro BA @FPR5 | 97,5 | **97,7** | **97,7** |
| Tiny native · resize256 BA @FPR5 | **95,0** · 91,1 | 94,7 · **92,2** | 94,6 · 88,0 |
| IoU samecat\_origBG · selfcond\_origBG · diffcat\_origBG | 0,932 · 0,634 · 0,630 | 0,948 · **0,661** · 0,637 | **0,962** · 0,654 · **0,643** |

**Paired bootstrap ΔAUC so với r = 8 \[CI 95 %\].**

| Benchmark | r4 − r8 | r16 − r8 |
| --- | --: | --: |
| Tiny native | +0,0031 \[0,0023; 0,0040\] | +0,0042 \[0,0030; 0,0054\] |
| Tiny JPEG80 | +0,0027 \[0,0019; 0,0039\] | +0,0053 \[0,0041; 0,0067\] |
| Tiny resize256 | +0,0010 \[−0,0001; 0,0024\] | +0,0031 \[0,0020; 0,0044\] |
| B-Free selfcond\_origBG | −0,0052 \[−0,0064; −0,0039\] | +0,0029 \[0,0017; 0,0041\] |
| IoU samecat\_origBG | −0,016 \[−0,017; −0,016\] | +0,014 \[0,013; 0,014\] |

**Nhận xét.**

1. **Phân loại không nhạy với rank.** Ba rank có cùng điểm mạnh và điểm yếu (yếu ở resize256, ADM, selfcond\_origBG; mạnh ở SD1.5, Wukong, các nhánh inpaint). r4 đạt kết quả ngang r8 với một nửa tham số train.
2. **r16 xếp hạng tốt nhất nhưng ngưỡng kém ổn định nhất:** AUC Tiny cao nhất (+0,004), nhưng BA ở ngưỡng 0,5 giảm (selfcond 92,5) và sau hiệu chỉnh, resize256 kém rõ (88,0 so với 92,2).
3. **Định vị tăng theo rank** trên kiểu dữ liệu train (IoU 0,932 → 0,948 → 0,962), rõ nhất khi vùng sửa nhỏ (mask 5–15 %: 0,900 → 0,922 → 0,941); trên nhánh chưa thấy, r8 ≈ r16 > r4.
4. **Lựa chọn:** giữ r = 8, cân bằng giữa phân loại và định vị. Giảm rank không rút ngắn thời gian train (phần tốn là backbone) và không đổi chi phí suy luận (LoRA gộp được vào trọng số). Các chênh 0,003–0,005 AUC có ý nghĩa với mẫu test nhưng cần so với dao động giữa các seed.

## 6. Vị trí gắn LoRA (24 block, 12 và 6 block cuối)

LoRA cần có ở cả các block đầu: chỉ gắn vào 12 hoặc 6 block cuối làm B-Free macro AUC giảm từ 0,996 xuống 0,977 / 0,956 và gần như mất định vị ở nhánh khó selfcond\_origBG. Các block không có LoRA giữ nguyên DINOv3 gốc và chạy không tính gradient; r = 8 ở mọi biến thể, trừ cột r = 4 để so cùng số tham số với last-12.

![selfcond_origBG theo vị trí LoRA](bao_cao_ablation_A2pix_hinh_vi_tri_lora.png)

*Nguồn: predictions_bfree.csv của 4 lần test; 10.304 ID B-Free valid, IoU trên 10.158 ảnh fake có mask.*

|  | last-6 (block 19–24) | last-12 (block 13–24) | 24 block, r = 4 | **24 block, r = 8** |
| --- | --: | --: | --: | --: |
| Tham số train | 0,79M | 1,57M | 1,57M | 3,15M |
| Thời gian train T4 | **3,27 h** | 4,42 h | 6,84 h | \~6,8 h |
| val\_loss · val processed BA | 0,0532 · 97,90 | 0,0266 · 98,75 | **0,0115 · 99,43** | 0,0132 · 99,23 |
| B-Free macro BA / AUC | 88,74 / 0,956 | 91,94 / 0,977 | **96,63** / 0,995 | 96,61 / **0,996** |
| selfcond BA / AUC | 79,2 / 0,955 | 89,1 / 0,990 | **97,5 / 0,999** | 96,0 / 0,999 |
| 4 nhánh inpaint, BA | 98,6–98,9 | 99,5–99,8 | 99,8–99,9 | 99,8–99,9 |
| B-Free macro BA @FPR5 | 90,1 | 93,9 | 97,5 | **97,7** |
| Tiny native BA / AUC | 90,4 / 0,980 | 90,5 / 0,988 | **91,7 / 0,991** | 90,3 / 0,988 |
| Tiny JPEG80 BA / AUC | 87,8 / 0,972 | 88,2 / 0,983 | **90,5 / 0,988** | 90,1 / 0,986 |
| Tiny resize256 BA / AUC | **86,7** / 0,972 | 85,3 / 0,974 | 83,9 / 0,972 | 81,8 / 0,971 |
| Tiny Midjourney BA / AUC | 70,1 / 0,931 | 74,4 / 0,968 | **87,9 / 0,993** | 87,3 / 0,990 |
| Tiny native · resize256 BA @FPR5 | 93,2 · 91,1 | 94,8 · 92,0 | **95,0** · 91,1 | 94,7 · **92,2** |
| Định vị samecat\_origBG IoU | 0,84 | 0,89 | 0,93 | **0,95** |

**Nhận xét.**

1. **Nhánh có dấu vết rõ không bị ảnh hưởng nhiều; nhánh tinh thì sụp.** Bốn nhánh inpaint vẫn ≥ 98,6 BA, nhưng selfcond\_origBG (trong vùng mask chỉ 3–41 % pixel đổi) mất cả phân loại lẫn định vị. Dấu vết tinh nằm ở đặc trưng cấp thấp của các block đầu; các block cuối của DINOv3 đã trừu tượng thành ngữ nghĩa nên chỉnh chúng không lấy lại được tín hiệu đó.
2. **Vị trí quan trọng hơn số tham số:** cùng 1,57M tham số, r = 4 trên 24 block hơn last-12 ở mọi chỉ số B-Free và ở định vị.
3. **Tiny gần như giữ ở ảnh sạch, nhưng Midjourney giảm mạnh.** BA cao hơn ở resize256 của last-6 / last-12 chủ yếu do ngưỡng (τ = −2,1 / −4,7 so với −5,4); sau hiệu chỉnh, bản 24 block vẫn ngang hoặc tốt hơn.
4. **Lựa chọn:** giữ LoRA trên cả 24 block. last-6 chỉ có lợi về thời gian train (nhanh gấp đôi). Chênh lệch ở đây lớn (0,02–0,19 AUC), vượt xa dao động giữa các seed có thể có.

## 7. Hiệu chỉnh ngưỡng chỉ dùng ảnh real (FPR5)

Phần lớn khoảng cách BA ngoài miền là do ngưỡng, không phải do khả năng phân biệt: với A2-pix, đặt τ = −5,40 (chấp nhận 5 % ảnh real bị báo nhầm là fake, tức phân vị 95 % điểm z của ảnh real trên validation) nâng Tiny native BA từ 90,3 lên 94,7 và resize256 từ 81,8 lên 92,2, mà không cần ảnh fake nào của miền mới.

**Vì sao ngưỡng 0,5 không phù hợp ngoài miền.** Trên validation trong miền, ngưỡng tối ưu BA xấp xỉ 0 vì real và fake tách quá xa. Ngoài miền, điểm z của ảnh fake bị kéo xuống (trung vị fake Tiny của A2: 3,4 ở native, 1,4 ở resize256), còn ảnh real vẫn ở khoảng −6 đến −7 cho cả COCO lẫn ImageNet. Ngưỡng oracle ngoài miền vì vậy nằm ở z ≈ −3 đến −5.

| Mô hình | τ | B-Free macro BA: 0,5 → FPR5 (oracle) | selfcond\_origBG | Tiny native | Tiny JPEG80 | Tiny resize256 |
| --- | --: | --: | --: | --: | --: | --: |
| **A2-pix** | −5,40 | 96,6 → **97,7** | 84,2 → **92,4** | 90,3 → 94,7 | 90,1 → 92,7 | 81,8 → 92,2 |
| A2 | −3,87 | 94,7 → 96,7 (97,7) | 75,0 → 87,9 | 88,1 → **94,8** (95,0) | 86,9 → **93,2** (93,7) | 80,8 → **92,7** (92,9) |
| CAPD | −3,79 | 94,9 → 96,5 (97,6) | 74,3 → 86,0 | 90,3 → 94,7 (94,8) | 87,5 → 90,8 (91,3) | 82,8 → 92,4 (93,1) |
| A2-CLIP | −1,77 | 92,5 → 95,8 (98,3) | – | 86,3 → 93,4 (95,4) | 79,5 → 87,2 (88,3) | 75,2 → 82,1 (84,1) |
| A1 (đóng băng) | 0,63 | 80,3 → 78,7 (81,7) | – | 84,9 → 86,9 (87,2) | 83,2 → 84,5 (84,5) | 84,8 → 86,5 (86,7) |

**Nhận xét.**

1. **Ngưỡng chuyển được sang miền mới:** BA sau FPR5 sát oracle (A2 Tiny native 94,8 so với 95,0), và real recall trên test vẫn gần mục tiêu 95 % (Tiny 95,7; B-Free 97,2 với A2).
2. **Mô hình có LoRA hưởng lợi nhiều nhất:** điểm real và fake vẫn tách nhau ngoài miền, chỉ bị dịch. Mô hình đóng băng (A1, A3) gần như không đổi vì điểm real và fake chồng lấn.
3. **Sau hiệu chỉnh, A2-pix tốt nhất trên B-Free và nhánh khó** (97,7; 92,4), còn trên Tiny ngang A2 (chênh ≤ 0,5 điểm).
4. **Độ ổn định của τ cũng là một tiêu chí:** các biến thể có τ lệch xa (r16: −5,78; ViT-S: −0,24) chuyển ngưỡng sang ảnh resize hoặc ảnh real miền khác kém hơn (r16 resize256 88,0; ViT-S Tiny 81,1).

## 8. Tổng kết và hạn chế

Cấu hình A2-pix (DINOv3 ViT-L/16, LoRA r = 8 trên cả 24 block, head GAP + Linear, L\_pix) được giữ vì mỗi lựa chọn đều có bằng chứng ở một mục trên.

| Yếu tố | Kết luận | Bằng chứng chính |
| --- | --- | --- |
| LoRA | Bắt buộc; yếu tố lớn nhất | +0,12 AUC B-Free, +0,35 selfcond\_origBG (mục 2) |
| Backbone DINOv3 thay CLIP | Nguồn chính của độ bền | +0,066 AUC Tiny resize256 (mục 2) |
| Head patch + MIL | Không giúp, dồn điểm về biên | −0,005 đến −0,029 AUC (mục 2) |
| L\_pix | Giúp cả định vị lẫn phân loại | IoU 0,95; selfcond\_origBG +0,025 AUC (mục 3) |
| Kích thước backbone | ViT-L cần cho tổng quát ngoài miền | Tiny resize256 AUC 0,971 / 0,907 / 0,776 (mục 4) |
| Rank LoRA | Không nhạy trong khoảng 4–16 | Chênh ≤ 0,005 AUC (mục 5) |
| Vị trí LoRA | Phải có ở cả các block đầu | selfcond\_origBG AUC 0,977 / 0,871 / 0,785 (mục 6) |
| Ngưỡng | Hiệu chỉnh bằng ảnh real là đủ | Tiny resize256 BA 81,8 → 92,2 (mục 7) |

**Hạn chế.**

- Mỗi cấu hình mới chạy một seed (42). Các chênh lớn (LoRA, vị trí LoRA, kích thước backbone) vượt xa dao động có thể có; các chênh nhỏ (rank, A2 so với A2-pix trên Tiny) cần thêm seed để khẳng định.
- α, learning rate (LoRA 1e-4, head 1e-3) và các lớp gắn LoRA (qkv, proj, fc1, fc2) đặt theo quy ước, chưa quét. Với Adam, α và learning rate gần tương đương nhau nên chỉ cố định một trong hai.
- IoU đo trên lưới patch 32 × 32, chưa ở mức pixel, nên chưa so trực tiếp được với các phương pháp phân vùng giả mạo.
- Mask của nhánh diffcat chưa phủ hết vùng bị đổi, nên IoU ở nhánh này bị đánh giá thấp.

**Thí nghiệm còn lại (đã có notebook).**

- [ ] Seed 43 / 44 cho A2-pix: độ dao động do huấn luyện (ưu tiên cao nhất).
- [ ] Backbone đóng băng + L\_pix: L\_pix có cần LoRA không.
- [ ] λ\_pix = 0,25 / 0,5 / 2: độ nhạy với trọng số loss định vị.
- [ ] IoU / F1 mức pixel và so sánh loss patch với loss segmentation (BCE + Dice, có và không có decoder).
- [ ] Nhãn patch từ |fake − real| thay cho mask chuẩn; GSD + LoRA (+ L\_pix) trên CLIP.

## 9. Bảng tổng hợp cho chương thực nghiệm

A2-pix tốt nhất hoặc ngang tốt nhất trên cả hai benchmark: B-Free macro BA 96,6 / AUC 0,996 và Tiny trung bình 8 case BA 88,5 / AUC 0,983, đồng thời giữ độ bền ngang các biến thể DINOv3 + LoRA (AUC tệ nhất 0,968) và cao hơn hẳn baseline GSD-P2 (0,864). "Tiny TB" = trung bình 8 case (native, fake JPEG96, JPEG90, JPEG80, resize 256, resize 560, blur σ = 1, resize256 + JPEG96). In đậm = tốt nhất trong cột; BA tính bằng %, ngưỡng 0,5.

**Bảng 4.a. Đóng góp của backbone, LoRA, head phân loại và giám sát patch.**

| Biến thể | Backbone | LoRA | Head phân loại | L\_pix | Tham số train | B-Free macro BA / AUC ↑ | selfcond\_origBG BA / AUC ↑ | Tiny TB BA / AUC ↑ | Tiny AUC tệ nhất ↑ |
| --- | --- | :-: | --- | :-: | --: | --: | --: | --: | --: |
| GSD-P2 (baseline) | CLIP-L | full FT | GSD | – | \~300M | 91,2 / 0,991 | 73,3 / 0,955 | 77,2 / 0,938 | 0,864 |
| A1 | DINOv3-L | – | GAP | – | 1.025 | 80,3 / 0,871 | 54,9 / 0,601 | 84,6 / 0,920 | 0,900 |
| A3 | DINOv3-L | – | CAPD | – | 0,28M | 79,1 / 0,864 | 54,0 / 0,598 | 79,7 / 0,866 | 0,845 |
| A2-CLIP | CLIP-L | ✓ | GAP | – | 3,54M | 92,5 / **0,996** | 76,0 / **0,982** | 79,9 / 0,957 | 0,896 |
| CAPD | DINOv3-L | ✓ | MIL + GAP phụ | – | 3,42M | 94,9 / 0,988 | 74,3 / 0,932 | 88,0 / 0,979 | 0,966 |
| A2 | DINOv3-L | ✓ | GAP | – | 3,15M | 94,7 / 0,992 | 75,0 / 0,952 | 86,5 / 0,983 | **0,971** |
| **A2-pix (đề xuất)** | DINOv3-L | ✓ | GAP | ✓ | 3,15M | **96,6 / 0,996** | **84,2** / 0,977 | **88,5 / 0,983** | 0,968 |

Đối chứng: A1 → A2 (LoRA), A2-CLIP → A2 (backbone), A2 → A2-pix (head định vị + L\_pix). So với A2, A2-pix tăng 1,9 điểm BA macro, 9,2 điểm BA selfcond\_origBG và 2,0 điểm BA Tiny TB; AUC Tiny TB ngang nhau (0,9830 so với 0,9825). A2-CLIP xếp hạng tốt ở ảnh sạch nhưng sụp khi ảnh bị resize (AUC tệ nhất 0,896).

**Bảng 4.b. Độ bền trên Tiny-GenImage (AUC).**

| Mô hình | Native ↑ | TB 7 case biến đổi ↑ | Tệ nhất ↑ | Case tệ nhất | Giảm native → tệ nhất ↓ |
| --- | --: | --: | --: | --- | --: |
| GSD-P2 | 0,978 | 0,933 | 0,864 | resize256 + JPEG96 | 0,114 |
| A2-CLIP | **0,990** | 0,952 | 0,896 | resize256 + JPEG96 | 0,094 |
| CAPD | 0,985 | 0,978 | 0,966 | resize256 + JPEG96 | 0,019 |
| A2 | 0,986 | 0,982 | **0,971** | resize256 + JPEG96 | **0,015** |
| **A2-pix** | 0,988 | **0,982** | 0,968 | resize256 + JPEG96 | 0,020 |

Các mô hình DINOv3 + LoRA giảm 0,015–0,020 AUC trong điều kiện xấu nhất, so với 0,094 (CLIP + LoRA) và 0,114 (CLIP fine-tune toàn bộ). A2-pix có AUC trung bình trên 7 case biến đổi cao nhất (0,9823 so với A2 0,9820); A2 giảm ít hơn một chút ở case tệ nhất.

**Bảng 4.c. Độ nhạy với cấu hình A2-pix (kích thước backbone, rank, phạm vi gắn LoRA).**

| Nhóm | Cấu hình | Tham số train | B-Free macro AUC ↑ | selfcond\_origBG AUC ↑ | Tiny TB BA / AUC ↑ | Tiny AUC tệ nhất ↑ | samecat\_origBG IoU ↑ |
| --- | --- | --: | --: | --: | --: | --: | --: |
| Backbone | ViT-S/16 | 0,59M | 0,990 | 0,970 | 76,1 / 0,844 | 0,764 | 0,892 |
|  | ViT-B/16 | 1,18M | 0,996 | **0,984** | 78,0 / 0,940 | 0,904 | 0,904 |
|  | **ViT-L/16** | 3,15M | 0,996 | 0,977 | **88,5 / 0,983** | **0,968** | **0,948** |
| Rank (24 block) | r = 4, α = 4 | 1,57M | 0,9950 | 0,971 | **89,6** / 0,985 | 0,969 | 0,932 |
|  | **r = 8, α = 8** | 3,15M | 0,9958 | 0,977 | 88,5 / 0,983 | 0,968 | 0,948 |
|  | r = 16, α = 16 | 6,29M | **0,9962** | **0,979** | 87,5 / **0,987** | **0,973** | **0,962** |
| Phạm vi block (r = 8) | 6 block cuối | 0,79M | 0,956 | 0,785 | **88,9** / 0,976 | 0,967 | 0,841 |
|  | 12 block cuối | 1,57M | 0,977 | 0,871 | 88,8 / 0,983 | 0,969 | 0,895 |
|  | **24 block** | 3,15M | **0,996** | **0,977** | 88,5 / **0,983** | 0,968 | **0,948** |

In đậm theo từng nhóm. Rank không đổi kết luận (chênh ≤ 0,005 AUC). Thu hẹp phạm vi LoRA giữ được Tiny (BA TB còn nhỉnh hơn nhờ ngưỡng lệch) nhưng mất nhánh khó trên B-Free (selfcond\_origBG 0,977 → 0,785). Cặp 24 block–r = 4 và 12 block cuối–r = 8 có cùng số tham số.

**Bảng 4.d. Khả năng định vị.**

| Mô hình | samecat\_origBG: trung vị patch-AUC (20 ảnh) ↑ | selfcond\_origBG: trung vị patch-AUC (20 ảnh) ↑ |
| --- | --: | --: |
| GSD-P2 | 0,22 | 0,44 |
| CAPD | 0,53 | 0,61 |
| A2 | 0,92 | 0,41 |
| A3 | 0,89 | 0,78 |
| A2-CLIP | 0,08 | 0,25 |
| **A2-pix** | **1,00** | **1,00** |

| A2-pix, toàn bộ ảnh có mask (10.158 / nhánh) | Patch-AUC TB ↑ | Patch-IoU ↑ | % ảnh AUC > 0,5 ↑ |
| --- | --: | --: | --: |
| samecat\_origBG (kiểu train) | 0,999 | 0,948 | 100,0 |
| selfcond\_origBG (chưa thấy) | 0,979 | 0,661 | 99,5 |
| diffcat\_origBG (chưa thấy) | 0,905 | 0,637 | 97,7 |

**Bảng 4.e. Balanced accuracy trước → sau hiệu chỉnh ngưỡng chỉ bằng ảnh thật.**

| Mô hình | τ | B-Free macro ↑ | selfcond\_origBG ↑ | Tiny native ↑ | Tiny JPEG80 ↑ | Tiny resize256 ↑ |
| --- | --: | --: | --: | --: | --: | --: |
| CAPD | −3,79 | 94,9 → 96,5 | 74,3 → 86,0 | 90,3 → 94,7 | 87,5 → 90,8 | 82,8 → 92,4 |
| A2 | −3,87 | 94,7 → 96,7 | 75,0 → 87,9 | 88,1 → **94,8** | 86,9 → **93,2** | 80,8 → **92,7** |
| **A2-pix** | −5,40 | 96,6 → **97,7** | 84,2 → **92,4** | 90,3 → 94,7 | 90,1 → 92,7 | 81,8 → 92,2 |

τ được chọn để chấp nhận 5 % ảnh thật bị báo nhầm là giả (FPR = 5 %), tức phân vị 95 % logit ảnh thật trên validation. Sau hiệu chỉnh, A2-pix dẫn trên B-Free và nhánh khó; trên Tiny ba mô hình chênh ≤ 0,5 điểm.
