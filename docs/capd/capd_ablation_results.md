# Ablation CAPD: kết quả (16/11/2026)

Cả 3 run có cùng dữ liệu train (B-Free `samecat_origBG`, giao thức GSD-P2), split, augmentation, LR, 3 VE, seed 42 và backbone DINOv3 ViT-L/16 + LoRA r=8, và đều dùng checkpoint best VE2. Chỉ khác ở head/loss.

Nguồn:
- CAPD-TN2: `hadinho0710/eval-train-capd-bfee-test-tiny-and-bfree`
- C3: `hadinho0710/test-capd-c3-nogap`
- A2: `hoangha071005/test-capd-a2-gap`

Ngưỡng 0,5. BA và recall tính bằng %. Một seed.

## Bảng 1: thành phần
| Model | PatchHead | Gộp LSE | L_neg | Nhánh phụ GAP + L_gap | Tham số train |
|---|:-:|:-:|:-:|:-:|--:|
| CAPD (đầy đủ) | ✓ | ✓ | ✓ | ✓ | 3,42M |
| C3: − nhánh GAP | ✓ | ✓ | ✓ | ✗ | 3,42M |
| A2: − PatchHead (GAP + Linear, BCE) | ✗ | ✗ (mean) | ✗ | ✗ | 3,15M |

## Bảng 2: B-Free valid (10.304 ID × 6 nhánh, cách gộp mặc định của từng model)
| Model | Macro BA | Macro AUC | selfcond BA | selfcond_origBG BA / AUC / fake rec | samecat_origBG BA | diffcat_origBG BA | Real recall | BA bỏ hàng/cột cuối |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| CAPD | **94,86** | 0,9883 | 95,9 | 74,3 / 0,932 / 48,9 | 99,8 | 99,6 | 99,67 | 50,0 |
| C3 | 94,67 | 0,9867 | **96,0** | 73,0 / 0,923 / 46,3 | 99,8 | 99,6 | 99,70 | 50,0 |
| A2 | 94,74 | **0,9915** | 94,3 | **75,0 / 0,952 / 50,2** | 99,8 | **99,7** | **99,84** | **94,75** |

## Bảng 3: Tiny-GenImage (7.000 ảnh, hoàn toàn ngoài miền)
| Model | native BA | native AUC | native AUC (bỏ patch pad) | JPEG80 BA / AUC | resize256 BA / AUC | resize256 + JPEG96 BA / AUC | resize560 BA / AUC |
|---|--:|--:|--:|--:|--:|--:|--:|
| CAPD | **90,3** | 0,985 | **0,997** | 87,5 / 0,971 | 82,8 / 0,971 | 82,5 / 0,966 | 91,5 / 0,989 |
| C3 | 89,9 | 0,976 | **0,997** | **87,6** / 0,955 | 82,8 / 0,970 | 82,4 / 0,966 | **91,7** / 0,990 |
| A2 | 88,1 | **0,986** | 0,985 | 86,9 / **0,982** | 80,8 / **0,974** | 80,6 / **0,971** | 90,6 / 0,990 |

- Fake / real recall ở Tiny native:
  - CAPD: 81,1 / 99,5.
  - C3: 80,4 / 99,5.
  - A2: 76,4 / 99,8.

## Bảng 4: validation in-domain (2.000 ID B-Free, VE2)
| Model | native BA / AUC | processed BA | fake rec processed, mask nhỏ |
|---|--:|--:|--:|
| CAPD | 99,85 / 0,9998 | 99,03 | 97,2 |
| C3 | 99,80 / 0,9996 | 98,95 | 97,3 |
| A2 | **99,88 / 1,0000** | **99,15** | 97,2 |

## Nhận xét
1. **Nhánh phụ GAP (CAPD so với C3):** ảnh hưởng nhỏ nhưng nhất quán về phía có lợi.
   - Macro BA +0,19, AUC +0,0016; selfcond_origBG +1,3 BA.
   - Tiny AUC (cách gộp đầy đủ) 0,985 so với 0,976; JPEG80 AUC 0,971 so với 0,955.
   - Không phải nguyên nhân dồn biên: C3 vẫn có inner BA 50.
2. **PatchHead + LSE + L_neg (CAPD so với A2):** kết quả **trái chiều**.
   - **B-Free:** không giúp. Macro BA ngang nhau (94,86 so với 94,74). AUC thấp hơn A2 (0,988 so với 0,992). Nhánh khó selfcond_origBG kém hơn (AUC 0,932 so với 0,952).
   - **Tiny ngoài miền:** giúp ở BA (+2,2 native, +2,0 resize256). AUC tốt hơn rõ khi bỏ patch pad (0,997 so với 0,985). Nhưng AUC đầy đủ ngang nhau, và A2 bền hơn khi nén/resize (JPEG80 AUC 0,982 so với 0,971).
   - **Định vị:** CAPD dồn hết điểm vào hàng/cột cuối (inner BA 50). A2 thì không (94,75).
3. Chênh lệch trên B-Free giữa ba model đều **dưới khoảng 1 điểm BA**, với một seed. Cần seed 43/44 hoặc bootstrap CI trước khi kết luận.
4. **Hàm ý cho claim:** trên dữ liệu ghép cặp B-Free, đóng góp chính đến từ dữ liệu + backbone (cả ba đạt macro BA khoảng 94,7–94,9, so với GSD-aug-Tiny 81,1). PatchHead + MIL chưa chứng minh được lợi thế trên B-Free; lợi thế chỉ thấy ở Tiny (BA, AUC bỏ pad).

## Bảng 5: so với GSD-P2 (cùng dữ liệu train B-Free samecat_origBG). Số GSD-P2 do chủ dự án cung cấp 16/11
| Nhánh | GSD-P2 BA / AUC | CAPD BA / AUC | C3 BA / AUC | A2 BA / AUC |
|---|--:|--:|--:|--:|
| selfcond (sinh toàn phần) | 80,7 / 0,991 | 95,9 / 0,998 | **96,0** / 0,998 | 94,3 / 0,997 |
| selfcond_origBG | 73,3 / **0,955** | 74,3 / 0,932 | 73,0 / 0,923 | **75,0** / 0,952 |
| samecat | 97,0 / 0,999 | **99,8** / 1,000 | **99,8** / 1,000 | **99,8** / 1,000 |
| samecat_origBG (in-domain) | 99,7 / 0,9999 | 99,8 / 0,9999 | 99,8 / 0,9999 | 99,8 / 1,000 |
| diffcat | 97,5 / 0,999 | **99,8** / 1,000 | **99,8** / 1,000 | **99,8** / 1,000 |
| diffcat_origBG | 98,9 / 0,9995 | 99,6 / 0,9999 | 99,6 / 0,9999 | **99,7** / 0,9999 |
| **macro** | 91,2 / 0,991 | **94,9** / 0,988 | 94,7 / 0,987 | 94,7 / **0,992** |
| Tham số train | ~300M (CLIP full FT) | 3,42M | 3,42M | 3,15M |

- Real recall của GSD-P2 khoảng 99,6–99,8 (suy ra từ BA và fake recall), ngang CAPD (99,67).
- **Khoảng cách BA đến chủ yếu từ các nhánh sinh toàn phần**: selfcond +15 điểm; samecat / diffcat +2–3 điểm. GSD-P2 chỉ train origBG nên fake recall trên selfcond chỉ 61,8 (CAPD 92,1).
- **AUC gần như ngang nhau** (macro 0,991 so với 0,988–0,992). Ở selfcond_origBG, GSD-P2 AUC 0,955 cao hơn CAPD (0,932), ngang A2 (0,952).
- Vậy cùng dữ liệu, lợi thế của nhóm DINOv3 + LoRA là:
  - (a) tổng quát sang ảnh sinh toàn phần **ở ngưỡng 0,5** tốt hơn, tức hiệu chỉnh tốt hơn;
  - (b) ít tham số train hơn khoảng 100 lần.
  - Khả năng xếp hạng (AUC) **chưa hơn** GSD-P2.
## Bảng 6: Tiny-GenImage ngoài miền, cùng dữ liệu train B-Free (số GSD-P2 do chủ dự án cung cấp 16/11)
| Case | GSD-P2 BA / AUC | CAPD BA / AUC | C3 BA / AUC | A2 BA / AUC |
|---|--:|--:|--:|--:|
| native | 81,3 / 0,978 | **90,3** / 0,985 (bỏ pad 0,997) | 89,9 / 0,976 (bỏ pad 0,997) | 88,1 / **0,986** |
| fake JPEG96 | 78,5 / 0,970 | **89,8** / 0,986 | **89,8** / 0,978 | 87,9 / **0,987** |
| all JPEG90 | 78,3 / 0,956 | **89,5** / 0,984 | **89,5** / 0,974 | 88,8 / **0,987** |
| all JPEG80 | 77,4 / 0,934 | 87,5 / 0,971 | **87,6** / 0,955 | 86,9 / **0,982** |
| resize 256 | 69,8 / 0,870 | **82,8** / 0,971 | **82,8** / 0,970 | 80,8 / **0,974** |
| resize 560 | 79,7 / 0,970 | 91,5 / 0,989 | **91,7** / **0,990** | 90,6 / **0,990** |
| blur σ=1 | 84,3 / 0,965 | **89,8** / 0,979 | 89,6 / 0,966 | 88,1 / **0,983** |
| resize256 + JPEG96 | 68,6 / 0,864 | **82,5** / 0,966 | 82,4 / 0,966 | 80,6 / **0,971** |

**Fake recall ở Tiny native theo generator (GSD-P2 / CAPD):**
- ADM: 49,6 / 57,6
- BigGAN: 69,8 / 75,8
- GLIDE: 62,8 / 82,2
- Midjourney: 36,6 / 55,0
- SD1.5: 76,4 / 99,4
- VQDM: 72,2 / 97,8
- Wukong: 78,0 / 99,8

**AUC theo generator (GSD-P2 / CAPD):**
- ADM: 0,967 / 0,931 (ADM là chỗ duy nhất GSD-P2 hơn)
- Midjourney: 0,953 / 0,986
- Các generator còn lại: GSD-P2 0,979–0,993; CAPD 0,989–1,000

**Nhận xét:**
- Trên Tiny, cả ba model DINOv3 + LoRA đều **hơn GSD-P2 rõ ở cả BA (+7 đến +14 điểm) lẫn AUC**.
- Khoảng cách lớn nhất khi ảnh bị biến đổi:
  - resize256: AUC 0,97 so với 0,87;
  - resize256 + JPEG96: 0,97 so với 0,86;
  - JPEG80: 0,97–0,98 so với 0,93.
- Đây là bằng chứng mạnh nhất cho lợi thế tổng quát ngoài miền và độ bền với biến đổi ảnh.

## Việc nên làm tiếp
- Bootstrap CI cho chênh lệch, từ `predictions_*.csv` đã có.
- Seed 43 cho CAPD và A2.
- C1 (bỏ L_neg), B1 (PatchHead + mean).
- F3: eval GSD-P2 (cùng dữ liệu) để có baseline.

## Bảng 7: ablation đầy đủ có A1 và A3 (16/11). A1 eval: `hadinho0710/test-capd-a1-v1335`; A3 eval: `hoangha071005/test-eval-capd-a3-kaggle-v1410`.
Thành phần: Backbone DINOv3 ViT-L/16 cho mọi dòng trừ GSD-P2 (CLIP ViT-L/14 fine-tune toàn bộ). Cùng dữ liệu train B-Free samecat_origBG, giao thức GSD-P2, seed 42.

| Model | LoRA | PatchHead | LSE | L_neg | Nhánh GAP + L_gap | Tham số train |
|---|:-:|:-:|:-:|:-:|:-:|--:|
| GSD-P2 | full FT | ✗ | ✗ | ✗ | ✗ | ~300M |
| A1 | ✗ | ✗ | ✗ (mean) | ✗ | ✗ | 1.025 |
| A3 | ✗ | ✓ | ✓ | ✓ | ✓ | 0,28M |
| A2-CLIP (backbone CLIP ViT-L/14) | ✓ | ✗ | ✗ (mean) | ✗ | ✗ | 3,54M |
| A2 | ✓ | ✗ | ✗ (mean) | ✗ | ✗ | 3,15M |
| C3 | ✓ | ✓ | ✓ | ✓ | ✗ | 3,42M |
| CAPD | ✓ | ✓ | ✓ | ✓ | ✓ | 3,42M |

### B-Free valid (BA % / AUC)
| Model | selfcond | selfcond_origBG | samecat | samecat_origBG | diffcat | diffcat_origBG | **Macro** | Real rec | Inner BA |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| GSD-P2 | 80,7 / 0,991 | 73,3 / 0,955 | 97,0 / 0,999 | 99,7 / 0,9999 | 97,5 / 0,999 | 98,9 / 0,9995 | 91,2 / 0,991 | ~99,7 | – |
| A1 | 73,9 / 0,812 | 54,9 / 0,601 | 90,6 / 0,971 | 81,8 / 0,896 | 92,1 / 0,988 | 88,6 / 0,956 | 80,3 / 0,871 | 86,3 | 80,3 |
| A2-CLIP | 82,9 / 0,997 | **76,0 / 0,982** | 98,3 / 0,9998 | **99,9 / 1,000** | 98,6 / 0,9999 | 99,6 / 0,9999 | 92,5 / **0,996** | **99,9** | 92,5 |
| A3 | 62,3 / 0,739 | 54,0 / 0,598 | 90,1 / 0,966 | 88,0 / 0,950 | 90,8 / 0,971 | 89,6 / 0,961 | 79,1 / 0,864 | 90,3 | 78,8 |
| A2 | 94,3 / 0,997 | **75,0** / 0,952 | 99,8 / 1,000 | 99,8 / 1,000 | 99,8 / 1,000 | **99,7** / 0,9999 | 94,7 / **0,992** | **99,8** | **94,8** |
| C3 | **96,0** / 0,998 | 73,0 / 0,923 | 99,8 / 1,000 | 99,8 / 0,9999 | 99,8 / 1,000 | 99,6 / 0,9999 | 94,7 / 0,987 | 99,7 | 50,0 |
| CAPD | 95,9 / 0,998 | 74,3 / 0,932 | 99,8 / 1,000 | 99,8 / 0,9999 | 99,8 / 1,000 | 99,6 / 0,9999 | **94,9** / 0,988 | 99,7 | 50,0 |

### Tiny-GenImage ngoài miền (BA % / AUC, 7.000 ảnh)
| Model | native | fake JPEG96 | all JPEG90 | all JPEG80 | resize256 | resize560 | blur σ=1 | resize256 + JPEG96 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| GSD-P2 | 81,3 / 0,978 | 78,5 / 0,970 | 78,3 / 0,956 | 77,4 / 0,934 | 69,8 / 0,870 | 79,7 / 0,970 | 84,3 / 0,965 | 68,6 / 0,864 |
| A1 | 84,9 / 0,921 | 84,5 / 0,914 | 84,4 / 0,912 | 83,2 / 0,900 | **84,8** / 0,933 | 87,5 / 0,941 | 83,2 / 0,911 | **84,3** / 0,924 |
| A2-CLIP | 86,3 / **0,990** | 80,4 / 0,982 | 79,8 / 0,969 | 79,5 / 0,953 | 75,2 / 0,908 | 80,0 / 0,984 | 86,8 / 0,972 | 71,2 / 0,896 |
| A3 | 80,1 / 0,859 (bỏ pad 0,893) | 80,1 / 0,856 | 79,7 / 0,856 | 78,5 / 0,845 | 79,5 / 0,886 | 80,3 / 0,890 | 79,5 / 0,852 | 79,5 / 0,882 |
| A2 | 88,1 / **0,986** | 87,9 / **0,987** | 88,8 / **0,987** | 86,9 / **0,982** | 80,8 / **0,974** | 90,6 / **0,990** | 88,1 / **0,983** | 80,6 / **0,971** |
| C3 | 89,9 / 0,976 | **89,8** / 0,978 | **89,5** / 0,974 | **87,6** / 0,955 | 82,8 / 0,970 | **91,7** / **0,990** | 89,6 / 0,966 | 82,4 / 0,966 |
| CAPD | **90,3** / 0,985 | **89,8** / 0,986 | **89,5** / 0,984 | 87,5 / 0,971 | 82,8 / 0,971 | 91,5 / 0,989 | **89,8** / 0,979 | 82,5 / 0,966 |

- A1 Tiny native theo generator (BA / AUC): ADM 81,4 / 0,882; BigGAN 89,3 / 0,959; GLIDE 86,2 / 0,934; Midjourney 70,8 / 0,748; SD1.5 86,4 / 0,949; VQDM 89,9 / 0,985; Wukong 90,3 / 0,973. Real recall 82,6.
- A3 Tiny native theo generator (BA / AUC): ADM 79,8 / 0,865; BigGAN 88,9 / 0,930; GLIDE 83,4 / 0,891; Midjourney 62,2 / 0,668; SD1.5 75,1 / 0,815; VQDM 88,9 / 0,945; Wukong 82,2 / 0,892. Real recall 92,5, fake recall 67,7.

### Nhận xét A1
1. **LoRA là thành phần quan trọng nhất (A2 so với A1):** B-Free macro BA +14,4 (80,3 → 94,7), AUC 0,871 → 0,992. Tiny native AUC 0,921 → 0,986. Nhánh khó selfcond_origBG: A1 gần đoán bừa (AUC 0,601).
2. **Không có LoRA vẫn tổng quát được:** A1 chỉ 1.025 tham số, nhưng trên Tiny BA (84,9) đã hơn GSD-P2 (81,3) ở mọi case, dù AUC native thấp hơn (0,921 so với 0,978).
3. **Đặc trưng đóng băng rất bền với biến đổi ảnh:** BA của A1 gần như phẳng (83,2–87,5) qua mọi case. Ở resize256 và resize256 + JPEG96, A1 có **BA cao nhất trong mọi model** (84,8 / 84,3, so với CAPD 82,8 / 82,5) và AUC hơn GSD-P2 (0,933 so với 0,870). Độ sụt AUC native → resize256: A1 +0,013 (không sụt), CAPD −0,014, GSD-P2 −0,108. Nhưng ở BA, lợi thế này một phần do ngưỡng: real recall của A1 thấp (≈ 82), nên BA ít nhạy với dịch chuyển điểm.
4. **Đối chiếu dự đoán:** B-Free macro BA dự đoán 74–80 → thật 80,3; AUC 0,84–0,90 → 0,871; nhánh sinh toàn phần cao hơn origBG → đúng; selfcond_origBG dự đoán 58–65 → thật 54,9 (kém hơn dự đoán). Tiny: dự đoán bền với resize/JPEG → đúng; BA native cao hơn dự đoán (84,9).
5. **Kết luận cho paper:** độ chính xác trong miền và khả năng xếp hạng (AUC) chủ yếu nhờ LoRA; độ bền ngoài miền một phần đến từ việc giữ đặc trưng DINOv3 gần bản gốc (đóng băng hoặc LoRA), trái với fine-tune toàn bộ (GSD-P2). Head + loss MIL đóng góp nhỏ.

### Nhận xét A3 (đóng băng + PatchHead + loss đầy đủ)
1. **Trong miền A3 hơn A1, ngoài miền A3 kém A1.**
   - In-domain (val; nhánh samecat_origBG): A3 89,3 / 88,0 BA so với A1 81,7 / 81,8.
   - Nhánh sinh toàn phần selfcond: A3 62,3 / 0,739 so với A1 73,9 / 0,812. B-Free macro: 79,1 / 0,864 so với 80,3 / 0,871.
   - Tiny native: A3 80,1 / 0,859 so với A1 84,9 / 0,921; kém A1 ở mọi case và mọi generator.
   - Giả thuyết: khi backbone đóng băng, PatchHead + LSE học **dấu vết cục bộ đặc thù của inpainting** (vùng bị sửa trong ảnh real), nên tốt trên dữ liệu kiểu train nhưng kém trên ảnh sinh toàn phần (selfcond, Tiny). Linear trên GAP (A1) học tín hiệu toàn cục, nên tổng quát tốt hơn.
2. **Không dồn biên (xác nhận trên B-Free):** inner BA 78,8 ≈ BA 79,1. Kết hợp CAPD / C3 (inner BA 50): hiện tượng dồn biên cần **LoRA + LSE**.
3. **Nhạy với patch pad ở Tiny:** AUC bỏ patch pad 0,893 so với đầy đủ 0,859. Ảnh Tiny được pad replicate tới bội 16; với đặc trưng đóng băng, patch pad bị chấm điểm sai. (B-Free 512 không có pad nên full = nopad.)
4. **Vẫn bền với nén/resize** như A1: AUC native 0,859 → resize256 0,886, JPEG80 0,845.
5. **Đối chiếu dự đoán:** mình dự đoán A3 > A1 ở mọi benchmark. **Sai ở ngoài miền**: B-Free macro dự đoán 80–86 → 79,1; Tiny dự đoán 75–85 / 0,85–0,93 → 80,1 / 0,859 (cận dưới).
6. **Hàm ý cho paper:**
   - Head + loss MIL **không giúp tổng quát**: không LoRA thì làm giảm khả năng tổng quát (A3 < A1), có LoRA thì gần như không đổi (CAPD ≈ A2).
   - Lợi thế ngoài miền đến từ LoRA + đặc trưng DINOv3 gần bản gốc, với head đơn giản (GAP + Linear).
   - Nên cân nhắc **A2 làm cấu hình chính** (đơn giản hơn, AUC tốt nhất, không dồn biên), CAPD làm biến thể.

### Nhận xét A2-CLIP (17/11; eval `hadinho0710/test-capd-a2clip-gap`)
- Tiny native theo generator (BA / AUC): ADM 78,7 / 0,978; BigGAN 89,7 / 0,997; GLIDE 86,7 / 0,991; Midjourney 70,0 / 0,982; SD1.5 92,8 / 0,996; VQDM 91,8 / 0,995; Wukong 94,3 / 0,997. Real recall 99,2, fake recall 73,4.
1. **Ảnh sạch: CLIP + LoRA có AUC tốt nhất** (B-Free macro 0,996; selfcond_origBG 0,982; Tiny native 0,990), nhỉnh hơn cả A2 DINOv3.
2. **LoRA so với fine-tune toàn bộ (cùng backbone CLIP, A2-CLIP so với GSD-P2):** AUC tốt hơn ở mọi chỗ: B-Free macro 0,996 so với 0,991; selfcond_origBG 0,982 so với 0,955; Tiny native 0,990 so với 0,978; JPEG80 0,953 so với 0,934; resize256 0,908 so với 0,870. Lưu ý: GSD-P2 còn khác pipeline / head, nên đây không phải so sánh tách riêng hoàn toàn.
3. **DINOv3 so với CLIP (cùng LoRA + GAP, A2 so với A2-CLIP):** DINOv3 **bền hơn rõ khi ảnh bị biến đổi**: resize256 AUC 0,974 so với 0,908; resize256 + JPEG96 0,971 so với 0,896; JPEG80 0,982 so với 0,953. Ở ảnh sạch, CLIP ngang hoặc nhỉnh hơn (Tiny native 0,990 so với 0,986).
4. **BA ở ngưỡng 0,5 của A2-CLIP thấp vì model bảo thủ:** real recall khoảng 99,9 nhưng fake recall thấp (selfcond 66, Tiny 73, resize256 52). AUC cao cho thấy xếp hạng tốt; vấn đề là hiệu chỉnh ngưỡng khi ngoài miền.
5. **Phân rã lợi thế (AUC):**
   - LoRA (thay full FT): tăng AUC ở ảnh sạch, và tăng một phần độ bền.
   - DINOv3 (thay CLIP): ít thay đổi ở ảnh sạch, nhưng là nguồn chính của độ bền với resize / JPEG.
   - Head + loss MIL: đóng góp nhỏ (CAPD ≈ A2).

## Bảng 8: thành phần chi tiết của từng model (17/11)
Ký hiệu: ✓ có, ✗ không. PatchHead = LN → DWConv 3×3 → GELU → Conv1×1 1024→256 → GELU → Conv1×1 256→1. L_img = BCE trên logit ảnh sau gộp LSE (r=5) của PatchHead. L_neg = softplus(s_i) trên mọi patch của ảnh real (λ = 0,5). Nhánh GAP = Linear(mean token patch); L_gap = BCE trên nhánh GAP.
**Sửa 17/11:** A1 / A2 / A2-CLIP **chính là nhánh GAP + L_gap được giữ lại làm head chính**, với trọng số 1 suốt quá trình train (trong CAPD / A3 nó chỉ là nhánh phụ, trọng số 0,5 → 0 trong 315 bước đầu). Bảng trước ghi nhầm "L_img (mean)" cho các model này.

| Model | Backbone | Tinh chỉnh | PatchHead | Gộp LSE | L_img (trên LSE) | L_neg | Nhánh GAP → Linear | L_gap (trọng số) | Tham số train |
|---|---|---|:-:|:-:|:-:|:-:|:-:|:-:|--:|
| GSD-P2 | CLIP ViT-L/14 | full FT | ✗ | ✗ | ✗ | ✗ | – (head GSD, BCE) | – | ~300M |
| A1 | DINOv3 ViT-L/16 | đóng băng | ✗ | ✗ | ✗ | ✗ | ✓ (head chính) | ✓ (1, suốt) | 1.025 |
| A3 | DINOv3 ViT-L/16 | đóng băng | ✓ | ✓ | ✓ | ✓ | ✓ (phụ) | ✓ (0,5 → 0, warmup) | 0,28M |
| A2-CLIP | CLIP ViT-L/14 | LoRA r=8 | ✗ | ✗ | ✗ | ✗ | ✓ (head chính) | ✓ (1, suốt) | 3,54M |
| A2 | DINOv3 ViT-L/16 | LoRA r=8 | ✗ | ✗ | ✗ | ✗ | ✓ (head chính) | ✓ (1, suốt) | 3,15M |
| C3 | DINOv3 ViT-L/16 | LoRA r=8 | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | 3,42M |
| **CAPD** | DINOv3 ViT-L/16 | LoRA r=8 | ✓ | ✓ | ✓ | ✓ | ✓ (phụ) | ✓ (0,5 → 0, warmup) | 3,42M |

| Model | B-Free macro BA / AUC | selfcond_origBG AUC | Inner BA (B-Free) | Tiny native BA / AUC | Tiny JPEG80 AUC | Tiny resize256 AUC | Tiny resize256 + JPEG96 AUC |
|---|--:|--:|--:|--:|--:|--:|--:|
| GSD-P2 | 91,2 / 0,991 | 0,955 | – | 81,3 / 0,978 | 0,934 | 0,870 | 0,864 |
| A1 | 80,3 / 0,871 | 0,601 | 80,3 | 84,9 / 0,921 | 0,900 | 0,933 | 0,924 |
| A3 | 79,1 / 0,864 | 0,598 | 78,8 | 80,1 / 0,859 | 0,845 | 0,886 | 0,882 |
| A2-CLIP | 92,5 / **0,996** | **0,982** | 92,5 | 86,3 / **0,990** | 0,953 | 0,908 | 0,896 |
| A2 | 94,7 / 0,992 | 0,952 | **94,8** | 88,1 / 0,986 | **0,982** | **0,974** | **0,971** |
| C3 | 94,7 / 0,987 | 0,923 | 50,0 | 89,9 / 0,976 | 0,955 | 0,970 | 0,966 |
| **CAPD** | **94,9** / 0,988 | 0,932 | 50,0 | **90,3** / 0,985 | 0,971 | 0,971 | 0,966 |

### Đóng góp từng thành phần (chênh AUC, thêm thành phần vào)
| Thay đổi | Cặp so sánh | B-Free macro AUC | Tiny native AUC | Tiny resize256 AUC |
|---|---|--:|--:|--:|
| + LoRA (head GAP) | A1 → A2 | **+0,121** | **+0,065** | +0,041 |
| + LoRA (head CAPD) | A3 → CAPD | **+0,124** | **+0,126** | **+0,085** |
| LoRA thay full FT (CLIP) | GSD-P2 → A2-CLIP | +0,005 | +0,012 | +0,038 |
| DINOv3 thay CLIP (LoRA + GAP) | A2-CLIP → A2 | −0,005 | −0,004 | **+0,066** |
| + PatchHead + LSE + L_img + L_neg, GAP thành nhánh phụ (đóng băng) | A1 → A3 | −0,007 | −0,062 | −0,047 |
| PatchHead + LSE + L_img + L_neg thay nhánh GAP + L_gap (có LoRA) | A2 → C3 | −0,005 | −0,010 | −0,004 |
| + nhánh GAP + L_gap phụ (warmup) | C3 → CAPD | +0,002 | +0,009 | +0,001 |

- LoRA là thành phần đóng góp lớn nhất; DINOv3 là nguồn chính của độ bền với resize; PatchHead + LSE + L_neg không cải thiện AUC (và làm dồn biên khi có LoRA); nhánh GAP + L_gap giúp rất nhỏ. Một seed; chênh dưới khoảng 0,01 AUC chưa chắc có ý nghĩa.

## Bảng 9: kiểm định thống kê (paired bootstrap, 17/11)
Phương pháp: paired bootstrap trên **cùng ảnh test** cho mọi model (dùng `z` trong `predictions_*.csv`).
- Tiny: 1.000 lần, lấy mẫu lại phân tầng theo nhãn (7.000 ảnh).
- B-Free: 500 lần, lấy mẫu lại theo **coco_id** (10.304 cụm, mỗi cụm 1 real + 6 fake).
Khoảng tin cậy 95 % theo phân vị; p hai phía từ tỉ lệ bootstrap của Δ ≤ 0 / ≥ 0. Chỉ phản ánh dao động do mẫu test, **không** phản ánh dao động do seed train (mới một seed). GSD-P2 không có file prediction nên không nằm trong kiểm định.

### AUC và CI 95 %
| Model | B-Free macro | selfcond_origBG | Tiny native | Tiny JPEG80 | Tiny resize256 | Tiny resize256 + JPEG96 |
|---|--:|--:|--:|--:|--:|--:|
| A1 | 0,871 [0,869–0,873] | 0,601 [0,599–0,603] | 0,921 [0,913–0,928] | 0,900 [0,893–0,908] | 0,933 [0,928–0,939] | 0,924 [0,918–0,930] |
| A3 | 0,864 [0,862–0,866] | 0,598 [0,595–0,601] | 0,859 [0,850–0,868] | 0,845 [0,835–0,854] | 0,886 [0,878–0,894] | 0,882 [0,874–0,889] |
| A2-CLIP | **0,996** [0,996–0,997] | **0,982** [0,980–0,983] | **0,990** [0,989–0,992] | 0,953 [0,948–0,957] | 0,908 [0,900–0,914] | 0,896 [0,888–0,903] |
| A2 | 0,992 [0,991–0,992] | 0,952 [0,949–0,955] | 0,986 [0,983–0,988] | **0,982** [0,979–0,984] | **0,974** [0,970–0,977] | **0,971** [0,967–0,974] |
| C3 | 0,987 [0,986–0,987] | 0,923 [0,919–0,926] | 0,976 [0,972–0,979] | 0,955 [0,950–0,960] | 0,970 [0,966–0,974] | 0,966 [0,962–0,970] |
| CAPD | 0,988 [0,988–0,989] | 0,932 [0,929–0,936] | 0,985 [0,982–0,988] | 0,971 [0,968–0,975] | 0,971 [0,967–0,974] | 0,966 [0,961–0,970] |

### Hiệu ứng từng thành phần: ΔAUC [CI 95 %], p
| Thành phần | Cặp | B-Free macro | selfcond_origBG | Tiny native | Tiny JPEG80 | Tiny resize256 | Tiny resize256 + JPEG96 |
|---|---|--:|--:|--:|--:|--:|--:|
| + LoRA (head GAP) | A1 → A2 | **+0,121** [0,119; 0,123] p<0,001 | **+0,351** p<0,001 | **+0,066** [0,059; 0,072] p<0,001 | **+0,081** p<0,001 | **+0,041** p<0,001 | **+0,047** p<0,001 |
| + LoRA (head CAPD) | A3 → CAPD | **+0,124** p<0,001 | **+0,334** p<0,001 | **+0,126** p<0,001 | **+0,127** p<0,001 | **+0,085** p<0,001 | **+0,084** p<0,001 |
| DINOv3 thay CLIP | A2-CLIP → A2 | −0,005 [−0,005; −0,004] p<0,001 | −0,030 p<0,001 | −0,004 [−0,007; −0,002] p<0,001 | **+0,029** p<0,001 | **+0,066** [0,060; 0,073] p<0,001 | **+0,075** [0,068; 0,082] p<0,001 |
| Head patch + MIL thay GAP (có LoRA) | A2 → C3 | −0,005 p<0,001 | −0,029 p<0,001 | −0,011 p<0,001 | −0,026 p<0,001 | −0,004 p=0,002 | −0,005 p<0,001 |
| Head patch + MIL thay GAP (đóng băng) | A1 → A3 | −0,007 p<0,001 | −0,003 p=0,08 | −0,062 p<0,001 | −0,056 p<0,001 | −0,047 p<0,001 | −0,042 p<0,001 |
| + nhánh GAP phụ + L_gap | C3 → CAPD | +0,002 p<0,001 | +0,009 p<0,001 | +0,010 p<0,001 | +0,016 p<0,001 | +0,000 p=0,56 | −0,001 p=0,38 |
| CAPD so với A2 | A2 → CAPD | −0,003 p<0,001 | −0,020 p<0,001 | −0,001 [−0,003; 0,001] p=0,23 | −0,010 p<0,001 | −0,003 p=0,004 | −0,006 p<0,001 |

Ngoài nhóm ablation (khác dữ liệu train, cùng kiến trúc CAPD): train Tiny (TN1) → train B-Free ghép cặp (TN2): B-Free macro AUC 0,870 → 0,988 (+0,118).

### Kết luận thống kê
1. **LoRA** là hiệu ứng lớn nhất và có ý nghĩa ở mọi benchmark (+0,04 đến +0,35 AUC).
2. **Dữ liệu ghép cặp B-Free** có hiệu ứng tương đương LoRA trên B-Free (+0,118).
3. **DINOv3** không giúp ở ảnh sạch (CLIP + LoRA nhỉnh hơn 0,004–0,03, có ý nghĩa), nhưng là nguồn chính của **độ bền với resize / JPEG** (+0,03 đến +0,075, có ý nghĩa).
4. **Head patch + MIL** (PatchHead + LSE + L_neg) **làm giảm AUC có ý nghĩa** so với GAP + Linear ở mọi benchmark; nhánh GAP phụ chỉ bù lại một phần. CAPD đầy đủ không hơn A2 ở bất kỳ benchmark nào (Tiny native ngang, p = 0,23).
5. Các chênh khoảng 0,005 AUC có ý nghĩa với mẫu test nhưng cần thêm seed để loại trừ dao động do train.

## Bảng 10: phân tích ngưỡng (17/11)
Từ `predictions_*.csv` (điểm z = logit ảnh) và `validation_predictions_ve*.csv` (val in-domain 2.000 ID, native + processed, checkpoint best).
- **Ngưỡng tối ưu BA trên val ≈ 0 cho mọi model** (CAPD 0,14; A2 −0,10; C3 −0,22; A2-CLIP 0,88): val in-domain tách quá dễ nên không cho thông tin về ngưỡng ngoài miền.
- **Ngưỡng oracle ngoài miền nằm ở z ≈ −3 đến −5** cho các model có LoRA: điểm ảnh fake ngoài miền bị kéo xuống (median fake Tiny của A2: 3,4 ở native; 1,4 ở resize256), còn ảnh real vẫn ở khoảng −6 đến −7 (COCO và ImageNet như nhau).
- **Hiệu chỉnh chỉ bằng ảnh real:** ngưỡng = phân vị 95% điểm z của ảnh real trên val (FPR real 5%). Không cần ảnh fake của miền mới.

| Model | Ngưỡng FPR5 | B-Free macro BA: 0,5 → FPR5 (oracle) | Tiny native | Tiny JPEG80 | Tiny resize256 | Tiny resize256 + JPEG96 |
|---|--:|--:|--:|--:|--:|--:|
| A2 | −3,87 | 94,7 → **96,7** (97,7) | 88,1 → **94,8** (95,0) | 86,9 → **93,2** (93,7) | 80,8 → **92,7** (92,9) | 80,6 → **92,1** (92,1) |
| CAPD | −3,79 | 94,9 → 96,5 (97,6) | 90,3 → 94,7 (94,8) | 87,5 → 90,8 (91,3) | 82,8 → 92,4 (93,1) | 82,5 → 91,7 (92,4) |
| C3 | −2,58 | 94,7 → 96,2 (97,4) | 89,9 → 93,6 (93,7) | 87,6 → 89,0 (90,0) | 82,8 → 91,5 (92,9) | 82,4 → 90,8 (92,2) |
| A2-CLIP | −1,77 | 92,5 → 95,8 (98,3) | 86,3 → 93,4 (95,4) | 79,5 → 87,2 (88,3) | 75,2 → 82,1 (84,1) | 71,2 → 78,8 (82,6) |
| A1 | 0,63 | 80,3 → 78,7 (81,7) | 84,9 → 86,9 (87,2) | 83,2 → 84,5 (84,5) | 84,8 → 86,5 (86,7) | 84,3 → 85,0 (85,1) |
| A3 | 0,54 | 79,1 → 78,0 (80,6) | 80,1 → 78,3 (80,9) | 78,5 → 77,2 (79,6) | 79,5 → 78,0 (81,1) | 79,5 → 77,6 (80,5) |

- Với A2: B-Free selfcond_origBG BA 75,0 → 87,9; real recall trên test vẫn 95,7 (Tiny) / 97,2 (B-Free), sát mục tiêu 95% → ngưỡng chuyển được sang miền mới.
- Ngưỡng FPR5 gần oracle (A2 Tiny: 94,8 so với 95,0), tức **phần lớn khoảng cách BA ngoài miền là do hiệu chỉnh, không phải do khả năng phân biệt**.
- Sau hiệu chỉnh, A2 ≥ CAPD ở mọi benchmark; lợi thế BA của CAPD ở ngưỡng 0,5 biến mất.
- A1 / A3 (đóng băng) gần như không hưởng lợi: điểm real và fake chồng lấn, không phải lệch ngưỡng.
- Hình: `baselines/capd/heatmap/ablation_17-11/threshold_analysis.png`.

## Bảng 11: heatmap điểm patch s_i (17/11, 3 ảnh B-Free minh hoạ)
Hình: `baselines/capd/heatmap/ablation_17-11/heatmap_bfree_<coco>.png` (coco 400, 1408: selfcond_origBG được phát hiện; 1906: bị bỏ sót bởi mọi model). **Cập nhật 17/11 13:30:** viền = mask chính thức của B-Free (`mask/mask/<id>.png`, ngưỡng > 127), số dưới đây tính lại theo mask chính thức.
Đo trên ảnh inpaint samecat_origBG (nền là pixel real dán lại):

| Model | s_i trong vùng sửa | s_i ở nền (ảnh fake) | s_i cùng vùng nền trong ảnh real | AUC patch: vùng sửa so với nền |
|---|--:|--:|--:|--:|
| CAPD | −5,5 … −6,1 | −4,7 … −5,6 | −11,9 … −13,4 | 0,38–0,61 (chỉ cột cuối đỏ) |
| A2 | +9,0 … +10,7 | +7,6 … +9,4 | −5,6 … −7,5 | 0,85–0,95 |
| A3 | −2,9 … −4,2 | −11,2 … −15,5 | −11,6 … −18,5 | 0,84–0,89 |
| A2-CLIP | +4,1 … +8,0 | +7,2 … +10,7 | −5,6 … −6,3 | **0,13–0,16 (ngược)** |

- **Có LoRA → điểm patch phản ánh quyết định toàn cục:** nền có pixel giống hệt ảnh real nhưng điểm đổi dấu (A2: −6,6 → +9,4) → thông tin "ảnh fake" được attention lan khắp token.
- **CAPD:** cả bản đồ xanh, chỉ cột cuối đỏ → xác nhận trực quan hiện tượng dồn biên.
- **A2:** đỏ toàn ảnh, vùng sửa đỏ hơn một chút (AUC patch 0,85–0,95): định vị yếu, chồng trên một dịch chuyển toàn cục.
- **A3 (đóng băng):** nền giữ nguyên như ảnh real, chỉ vùng sửa tăng → **định vị cục bộ thật**, nhưng biên độ nhỏ nên phân loại kém.
- **A2-CLIP:** nền đỏ hơn vùng sửa (AUC ngược) → không định vị được.
- Ca bỏ sót (1906 selfcond_origBG): ảnh fake chỉ khác real ở khoảng 1% pixel → gần như không có tín hiệu; giải thích vì sao nhánh selfcond_origBG khó.
- Chỉ 3 ảnh, là minh hoạ; muốn kết luận định lượng cần chạy trên toàn bộ nhánh origBG.

### Kiểm tra mask chính thức của B-Free (17/11)
- B-Free có **một mask cho mỗi coco_id** (`mask/mask/<id>.png`, 512×512, xám mềm ở biên), dùng chung cho mọi nhánh của ID đó.
- So pixel ảnh fake với ảnh real (|Δ| > 8), 3 ID minh hoạ:

| Nhánh | Pixel đổi trong mask | Pixel đổi ngoài mask | IoU (pixel đổi, mask) |
|---|--:|--:|--:|
| inpaint samecat_origBG | 77–94% | **0%** | 0,77–0,94 |
| inpaint diffcat_origBG | 96–98% | 8–16% | 0,60–0,90 |
| selfcond_origBG | **3–41%** | **0%** | 0,03–0,41 |
| inpaint samecat (không origBG) | 77–95% | 11–35% | 0,49–0,77 |
| selfcond (không origBG) | 3–42% | 10–33% | 0,02–0,28 |

- **Nhánh origBG (samecat):** ngoài mask là pixel real dán lại nguyên (0% thay đổi); trong mask đa số pixel đổi → mask chính thức khớp vùng bị sửa.
- **selfcond_origBG:** cũng dán nền real, nhưng trong mask model sinh lại gần giống ảnh gốc (chỉ 3–41% pixel đổi > 8; coco 1906 chỉ 3%) → nhãn "fake" đúng theo quy trình nhưng tín hiệu pixel rất yếu; giải thích nhánh khó và ca bỏ sót.
- **Nhánh không origBG:** toàn ảnh đi qua VAE nên cả ảnh là fake; pixel đổi > 8 ngoài mask chỉ là phần nhìn thấy được, mask không phải vùng fake duy nhất.
- diffcat_origBG có pixel đổi ngoài mask 8–16% (khác samecat_origBG): có thể do mask nới rộng / blending khi dán; cần kiểm thêm trên nhiều ảnh.
- Kết luận định vị ở Bảng 11 không đổi khi dùng mask chính thức (AUC patch samecat_origBG: CAPD 0,39–0,61; A2 0,85–0,95; A3 0,83–0,90; A2-CLIP 0,13–0,18).

### Heatmap thêm 20 ảnh (17/11)
Thư mục `baselines/capd/heatmap/ablation_17-11/more20/`: 20 ID lấy ngẫu nhiên (seed 2026) trong khoảng ID thứ 3.000–3.400 của B-Free valid; mỗi ID một hình (real, inpaint samecat_origBG, selfcond_origBG, selfcond × CAPD / A2 / A3 / A2-CLIP), kèm 2 hình tổng hợp `summary_inpaint_samecat_origBG.png`, `summary_selfcond_origBG.png` và `patch_auc_summary.json`.
AUC patch (trong mask B-Free so với nền), trung vị trên 20 ảnh (tỉ lệ ảnh có AUC > 0,5):

| Model | inpaint samecat_origBG | selfcond_origBG |
|---|--:|--:|
| CAPD | 0,53 (60%) | 0,61 (65%) |
| A2 | **0,92** (90%) | 0,41 (35%) |
| A3 | 0,89 (**95%**) | **0,78** (**85%**) |
| A2-CLIP | 0,08 (0%) | 0,25 (20%) |

- Xác nhận kết quả 3 ảnh: A3 định vị ổn định nhất (cả hai nhánh); A2 định vị tương đối tốt ở inpaint nhưng không ở selfcond_origBG và tô đỏ cả nền real; CAPD gần ngẫu nhiên; A2-CLIP ngược ở mọi ảnh (vùng sửa luôn "ít fake" hơn nền).
- Một ảnh có mask phủ toàn ảnh (184763) nên không tính được AUC.

## Bảng 12: A2-pix (A2 + head patch + L_pix), 18/11
Checkpoint `hoangha071005/checkpoint-capd-gap-fix` (best VE2, val_loss 0,0132); eval `hoangha071005/test-capd-a2pix`. Trainable 3.147.778 (A2 + 1.025). Mask: 2.000/2.000 ảnh fake val dùng mask B-Free chính thức (không fallback).

### Train / validation (2.000 ID B-Free)
| VE | val_loss | native BA / AUC | processed BA / AUC | fake rec processed nhỏ / vừa / lớn | pix AUC native / processed | IoU@0 native | s trong mask / nền fake / real (native) |
|---|--:|--:|--:|--:|--:|--:|--:|
| 1 | 0,0207 | 99,75 / 1,000 | 98,90 / 0,9993 | 97,3 / 99,9 / 100 | 0,997 / 0,993 | 0,91 | +6,0 / −5,4 / −8,0 |
| **2 (best)** | **0,0132** | 99,92 / 1,000 | 99,23 / 0,9998 | 99,1 / 99,7 / 100 | 0,999 / 0,996 | 0,95 | +7,3 / −7,0 / −10,1 |
| 3 | 0,1406 | 98,40 / 1,000 | 92,15 / 0,9995 | 100 / 100 / 100 | 0,999 / 0,997 | 0,93 | +9,1 / −7,0 / −10,0 |
- VE3: AUC vẫn ≈ 1 nhưng BA giảm (model chấm fake mạnh tay hơn, lệch ngưỡng) → val_loss tăng; best = VE2. So A2: val_loss 0,0152, processed BA 99,15.

### B-Free valid (BA % / AUC)
| Model | selfcond | selfcond_origBG | samecat | samecat_origBG | diffcat | diffcat_origBG | **Macro** | Real rec |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| GSD-P2 | 80,7 / 0,991 | 73,3 / 0,955 | 97,0 / 0,999 | 99,7 / 0,9999 | 97,5 / 0,999 | 98,9 / 0,9995 | 91,2 / 0,991 | ~99,7 |
| CAPD | 95,9 / 0,998 | 74,3 / 0,932 | 99,8 / 1,000 | 99,8 / 0,9999 | 99,8 / 1,000 | 99,6 / 0,9999 | 94,9 / 0,988 | 99,7 |
| A2 | 94,3 / 0,997 | 75,0 / 0,952 | 99,8 / 1,000 | 99,8 / 1,000 | 99,8 / 1,000 | 99,7 / 0,9999 | 94,7 / 0,992 | 99,8 |
| A2-CLIP | 82,9 / 0,997 | 76,0 / **0,982** | 98,3 / 0,9998 | 99,9 / 1,000 | 98,6 / 0,9999 | 99,6 / 0,9999 | 92,5 / 0,996 | 99,9 |
| **A2-pix** | **96,0 / 0,9985** | **84,2** / 0,977 | **99,8 / 1,000** | **99,9 / 1,000** | **99,8 / 1,000** | **99,9 / 1,000** | **96,6 / 0,996** | 99,8 |

### Tiny-GenImage (BA % / AUC)
| Model | native | fake JPEG96 | JPEG90 | JPEG80 | resize256 | resize560 | blur | resize256 + JPEG96 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| GSD-P2 | 81,3 / 0,978 | 78,5 / 0,970 | 78,3 / 0,956 | 77,4 / 0,934 | 69,8 / 0,870 | 79,7 / 0,970 | 84,3 / 0,965 | 68,6 / 0,864 |
| CAPD | 90,3 / 0,985 | 89,8 / 0,986 | 89,5 / 0,984 | 87,5 / 0,971 | **82,8** / 0,971 | **91,5** / 0,989 | 89,8 / 0,979 | **82,5** / 0,966 |
| A2 | 88,1 / 0,986 | 87,9 / 0,987 | 88,8 / 0,987 | 86,9 / 0,982 | 80,8 / **0,974** | 90,6 / **0,990** | 88,1 / 0,983 | 80,6 / **0,971** |
| **A2-pix** | **90,3 / 0,988** | **90,7 / 0,988** | **91,3 / 0,989** | **90,1 / 0,986** | 81,8 / 0,971 | 90,2 / 0,989 | **91,0 / 0,985** | 82,3 / 0,968 |
- A2-pix Tiny native theo generator (BA / AUC): ADM 76,4 / 0,944; BigGAN 84,9 / 0,994; GLIDE 88,2 / 0,992; Midjourney 87,3 / 0,990; SD1.5 99,8 / 1,000; VQDM 95,9 / 0,999; Wukong 99,6 / 1,000.

### Kiểm định paired bootstrap (ΔAUC [CI 95 %], p): A2 → A2-pix
| Benchmark | ΔAUC | | CAPD → A2-pix |
|---|--:|--:|--:|
| B-Free macro | **+0,0043** [0,0040; 0,0046] | p<0,001 | +0,0075 p<0,001 |
| B-Free selfcond_origBG | **+0,0245** [0,0228; 0,0263] | p<0,001 | |
| B-Free selfcond | +0,0011 | p<0,001 | |
| Tiny native | +0,0017 [0,0007; 0,0027] | p<0,001 | +0,0026 p<0,001 |
| Tiny JPEG80 | +0,0041 [0,0026; 0,0054] | p<0,001 | +0,0142 p<0,001 |
| Tiny resize256 | −0,0025 [−0,0039; −0,0012] | p<0,001 | +0,0008 p=0,60 |
| Tiny resize256 + JPEG96 | −0,0032 [−0,0047; −0,0016] | p<0,001 | +0,0024 p=0,09 |

### BA với ngưỡng hiệu chỉnh (FPR real 5% trên val; A2-pix ngưỡng z = −5,40)
| | A2 | A2-pix | CAPD |
|---|--:|--:|--:|
| B-Free macro | 96,7 | **97,7** | 96,5 |
| B-Free selfcond_origBG | 87,9 | **92,3** | 86,0 |
| Tiny native | 94,8 | 94,7 | 94,7 |
| Tiny JPEG80 | **93,2** | 92,7 | 90,8 |
| Tiny resize256 | **92,7** | 92,2 | 92,4 |

### Định vị trên toàn bộ B-Free valid (10.158 ảnh fake / nhánh có mask; patch trong mask so với nền)
| Nhánh | AUC patch trung bình (trung vị) | Tỉ lệ ảnh AUC > 0,5 | IoU@0 | s trong mask | s nền ảnh fake | s ảnh real |
|---|--:|--:|--:|--:|--:|--:|
| inpaint samecat_origBG (kiểu dữ liệu train) | **0,999** (1,000) | 100% | **0,95** | +7,3 | −7,0 | −10,1 |
| selfcond_origBG (không có lúc train) | 0,979 (0,999) | 99,5% | 0,66 | +2,0 | −6,8 | −10,1 |
| inpaint diffcat_origBG (không có lúc train) | 0,905 (0,954) | 97,7% | 0,64 | +7,3 | −3,0 | −10,1 |
- Đối chiếu 20 ảnh minh hoạ trước đó (AUC patch samecat_origBG / selfcond_origBG): A2 0,92 / 0,41; A3 0,89 / 0,78; CAPD 0,53 / 0,61.
- diffcat_origBG: nền ảnh fake bị đổi pixel ngoài mask 8–16% (xem mục kiểm tra mask) nên nền có điểm cao hơn (−3,0) và AUC thấp hơn.

### Kết luận A2-pix
1. **L_pix giải quyết được định vị mà không mất phân loại:** heatmap khớp mask gần tuyệt đối trên kiểu dữ liệu train (AUC patch 0,999, IoU 0,95) và tổng quát sang nhánh chưa thấy (selfcond_origBG 0,98, diffcat_origBG 0,91). Nền ảnh fake âm (−7) như ảnh real.
2. **Phân loại tốt nhất trên B-Free:** macro BA 96,6 / AUC 0,996 (cao nhất mọi model); nhánh khó selfcond_origBG BA 75,0 → 84,2 (+9,2), AUC +0,025, có ý nghĩa.
3. **Tiny:** AUC ảnh sạch và JPEG nhỉnh hơn A2 (có ý nghĩa); resize256 kém A2 0,003 (có ý nghĩa nhưng nhỏ). BA ở ngưỡng 0,5 ngang CAPD (90,3), cao hơn A2.
4. L_pix đóng vai trò giám sát mạnh hơn (biết chính xác vùng fake) → học dấu vết cục bộ thật, thay vì "lan quyết định toàn cục". Đề xuất **A2-pix làm mô hình chính**; cần seed 43 để xác nhận.
- **Heatmap A2-pix (18/11):** đã thêm cột A2-pix vào 23 hình heatmap (`baselines/capd/heatmap/ablation_17-11/` và `.../more20/`). AUC patch trung vị trên 20 ảnh: samecat_origBG 1,000, selfcond_origBG 1,000 (so A2 0,92 / 0,41; A3 0,89 / 0,78). Nền ảnh fake và ảnh real đều xanh; chỉ vùng mask đỏ. Nhánh selfcond (không origBG, toàn ảnh qua VAE): A2-pix vẫn chỉ tô đỏ vật thể, nền nhạt, nhưng điểm ảnh vẫn đúng là fake.

## Heatmap Tiny-GenImage (18/11)
`baselines/capd/heatmap/tiny_18-11/tiny_heatmap_<generator>.png`: 5 model (CAPD, A2, A3, A2-CLIP, A2-pix), case native. Mỗi generator 10 real + 10 fake (VQDM chỉ 4 fake), lấy từ 200 bản đồ mà eval lưu sẵn (`smaps_native.npz`, `save_smap_per_case=200`), chọn 10 ID đầu theo thứ tự sample_id. Đúng / tổng (ngưỡng 0,5) trên mẫu này: CAPD 120/134, A2 117/134, A3 104/134, A2-CLIP 113/134, A2-pix 121/134; Midjourney: A2-pix 18/20 so với A2 / CAPD 15/20.
- Ảnh real: A2-pix xanh đều toàn ảnh. Ảnh fake (sinh toàn phần): A2-pix thường đỏ ở vật thể chính và nhạt dần ra nền, vì train trên origBG (chỉ vật thể là fake). A2 / A2-CLIP đỏ / nhiễu toàn ảnh; CAPD xanh với cột phải đỏ (dồn biên); A3 yếu, nhiều ảnh fake bị chấm real.

## Heatmap GSD-P2 (18/11) — package `heatmap/gsd_heatmaps_package`
Package chạy theo notebook `heatmap_gsdp2_kaggle_v1420` (ckpt `hoangha071005/check-point-gsd-train-bfee-samecat-ori`). Gồm `maps_bfree.npz` (400 bản đồ 37×37 = 100 ID × 4 nhánh), `maps_tiny.npz` (280), `scores.csv` (680 dòng; z ≈ trung bình margin patch, sai lệch tối đa 0,003).
- Khớp ảnh: B-Free có đủ 23/23 ID đang so sánh (3 + 20), thêm 77 ID ngẫu nhiên (seed 2026). Tiny: 280/280 đúng danh sách, chứa đủ 134 ảnh đã vẽ cho 5 model.
- Đã đưa GSD-P2 thành cột đầu tiên trong các hình `ablation_17-11/`, `more20/`, `tiny_18-11/` (cùng thang màu đỏ/xanh, viền mask). PNG gốc của package dùng inferno + sigmoid, chỉ có GSD.
- AUC patch trung vị (20 ảnh; tỉ lệ ảnh có AUC > 0,5): samecat_origBG GSD 0,22 (10%) | CAPD 0,53 | A2 0,92 | A3 0,89 | A2-CLIP 0,08 | A2-pix 1,00 (95%). selfcond_origBG: GSD 0,44 (20%) | CAPD 0,61 | A2 0,41 | A3 0,78 | A2-CLIP 0,25 | A2-pix 1,00.
- Accuracy ảnh (ngưỡng 0,5) trên 100 ID B-Free: real 1,00; samecat_origBG 1,00; selfcond 0,48; selfcond_origBG 0,43. Tiny 134 ảnh: GSD 111/134 so với A2-pix 121/134 (adm 15, biggan 13, glide 16, mj 17, sd15 18, vqdm 14/14, wukong 18 trên 20).
- Kết luận: GSD-P2 là detector toàn ảnh. Ảnh inpaint đỏ đều cả ảnh (kể cả nền real), không định vị vùng sửa; selfcond gần như trắng/xanh, tức bỏ sót.

## Bảng 13: A2-pix theo định dạng bảng chi tiết của chủ dự án (25/11)
Nguồn: `hoangha071005/test-capd-a2pix` (`metrics_bfree.csv`, `tiny_eval/metrics.csv`, pooling `lse_full` = logit ảnh g của A2-pix). Precision / F1 tính từ tn / fp / fn / tp của từng case; "Mean case 1–5" = trung bình 5 nhánh đầu (bỏ diffcat_origBG) như bảng CAPD / GSD.
- Tiny native (7.000 ảnh): BA 90,30; AUC 98,77; AP 99,01; recall fake / real 80,89 / 99,71; precision fake / real 99,65 / 83,91; F1 fake / real 89,29 / 91,13.
- B-Free mean case 1–5: BA 95,96; AUC 99,50; AP 99,59; recall fake / real 92,14 / 99,78; precision fake / real 99,75 / 93,73; F1 fake / real 95,35 / 96,41. (6 nhánh: BA 96,61, AUC 99,58.)
- Từng nhánh (BA / AUC / AP; recall fake; precision real): selfcond 96,04 / 99,85 / 99,86; 92,29; 92,83 · selfcond_origBG 84,23 / 97,66 / 98,08; 68,69; 76,12 · samecat 99,82 / 100 / 100; 99,86; 99,86 · samecat_origBG 99,87 / 100 / 100; 99,96; 99,96 · diffcat 99,84 / 100 / 100; 99,90; 99,90 · diffcat_origBG 99,86 / 100 / 100; 99,94; 99,94. Real recall 99,78 (precision fake 99,68–99,78).
- Inner BA không áp dụng cho A2-pix: logit ảnh lấy từ GAP, không từ bản đồ patch (các cột lse_inner / lse_nopad trong metrics_bfree.csv là LSE trên bản đồ pix_head, không so được với Inner BA của các model khác).

## Bảng 14: A2-pix theo kích thước DINOv3 (ViT-L/16 · ViT-B/16 · ViT-S/16), 26/11
Nguồn test: ViT-L `hoangha071005/test-capd-a2pix`; ViT-B `hoangha071005/test-capda2pixel-vitb16-dino`; ViT-S `hadinho0710/test-capd-a2pix-vits`. Cùng A2-pix (LoRA r=8, GAP + BCE, pix_head + L_pix λ=1), cùng dữ liệu / split / LR / 3 VE, seed 42; chỉ đổi backbone. Ngưỡng FPR5 = phân vị 95% z của ảnh real trên val (native + processed) của VE best.

| | ViT-L/16 | ViT-B/16 | ViT-S/16 |
|---|--:|--:|--:|
| Tham số backbone / train | 300M / 3,15M | 86M / 1,18M | 21M / 0,59M |
| Thời gian train T4 · VE best | ~6,8 h · VE2 | 2,90 h · VE2 | 2,56 h · VE3 |
| val_loss · val processed BA | 0,013 · 99,23 | 0,027 · 98,28 | 0,070 · 95,35 |
| **B-Free macro AUC (6 nhánh)** | **0,9958** | **0,9958** | 0,9896 |
| B-Free macro BA @0,5 → @FPR5 | **96,6 → 97,7** | 93,8 → 96,9 | 93,6 → 93,9 |
| selfcond BA @0,5 / AUC | **96,0** / 0,9985 | 82,3 / 0,9924 | 82,2 / 0,9727 |
| selfcond_origBG BA @0,5 / AUC / @FPR5 | 84,2 / 0,977 / **92,4** | 83,9 / **0,984** / 91,6 | **85,9** / 0,970 / 86,7 |
| Real recall B-Free @0,5 | 99,78 | 99,77 | 98,47 |
| **Tiny native AUC** | **0,988** | 0,956 | 0,886 |
| Tiny native BA @0,5 → @FPR5 | **90,3 → 94,7** | 82,0 → 89,0 | 81,3 → 81,1 |
| Tiny real recall @0,5 | 99,7 | 98,9 | **85,0** |
| Tiny JPEG80 AUC / resize256 AUC | **0,986 / 0,971** | 0,928 / 0,907 | 0,814 / 0,776 |
| Định vị samecat_origBG AUC / IoU@0 | **0,999 / 0,948** | 0,997 / 0,904 | 0,996 / 0,892 |
| Định vị selfcond_origBG AUC / IoU@0 | 0,979 / 0,661 | **0,984 / 0,726** | 0,979 / 0,706 |
| Định vị diffcat_origBG AUC / IoU@0 | 0,905 / **0,637** | 0,905 / 0,612 | 0,901 / 0,609 |

Tiny 8 case (BA @0,5 / AUC): ViT-B native 82,0 / 0,956; fake JPEG96 81,7 / 0,959; JPEG90 81,7 / 0,946; JPEG80 80,4 / 0,928; resize256 67,3 / 0,907; resize560 80,5 / 0,974; blur 82,2 / 0,946; resize256 + JPEG96 68,0 / 0,904. ViT-S: 81,3 / 0,886; 80,1 / 0,879; 77,3 / 0,851; 74,0 / 0,814; 70,9 / 0,776; 77,7 / 0,921; 78,0 / 0,857; 69,6 / 0,764.
Tiny native theo generator (BA / AUC) ViT-L · ViT-B · ViT-S: ADM 76,4/0,943 · 64,4/0,870 · 72,0/0,812; BigGAN 84,9/0,994 · 75,9/0,958 · 77,8/0,841; GLIDE 88,2/0,992 · 72,3/0,939 · 77,8/0,860; Midjourney 87,3/0,990 · 87,8/0,978 · 84,0/0,896; SD1.5 99,8/1,000 · 95,9/0,995 · 88,2/0,969; VQDM 95,9/0,999 · 80,4/0,963 · 77,7/0,844; Wukong 99,6/1,000 · 97,3/0,998 · 91,8/0,983.
B-Free mean case 1–5 (định dạng Bảng 13), ViT-B / ViT-S: BA 92,64 / 92,53; AUC 99,50 / 98,76; AP 99,51 / 98,75; recall fake 85,51 / 86,60; recall real 99,77 / 98,47; precision fake 99,72 / 98,21; precision real 88,90 / 89,36; F1 fake 91,27 / 91,43; F1 real 93,61 / 93,35. Tiny native ViT-B / ViT-S: BA 82,00 / 81,33; AUC 95,58 / 88,63; AP 96,13 / 89,99; recall fake 65,06 / 77,69; recall real 98,94 / 84,97; precision fake 98,40 / 83,79; precision real 73,90 / 79,20; F1 fake 78,33 / 80,62; F1 real 84,61 / 81,98.

**Kết luận:**
1. **Trong miền (B-Free), ViT-B gần như bằng ViT-L:** AUC macro bằng nhau (0,9958); BA @0,5 thấp hơn 2,8 điểm chủ yếu do lệch ngưỡng ở nhánh sinh toàn phần selfcond (AUC 0,992 nhưng recall fake 65%); hiệu chỉnh ngưỡng FPR5 còn kém ViT-L 0,8 điểm (96,9 so với 97,7). ViT-S kém rõ hơn (AUC 0,990, BA hiệu chỉnh 93,9).
2. **Ngoài miền (Tiny) và độ bền phụ thuộc mạnh vào kích thước:** AUC native 0,988 → 0,956 → 0,886; resize256 0,971 → 0,907 → 0,776; JPEG80 0,986 → 0,928 → 0,814. ViT-B vẫn hơn GSD-P2 ở resize / JPEG (0,907 / 0,928 so với 0,870 / 0,934 JPEG80 gần bằng) nhưng thua GSD-P2 ở Tiny native AUC (0,956 so với 0,978). ViT-S thua GSD-P2 ở mọi case Tiny.
3. **ViT-S chấm nhầm ảnh real ngoài miền:** real recall Tiny 85% (z real trung bình −2,6 so với −5,7 trên B-Free real) và ngưỡng val FPR5 (−0,24) không chuyển được sang Tiny → đặc trưng ViT-S nhạy với khác biệt miền real (ImageNet JPEG so với COCO PNG).
4. **Định vị gần như không phụ thuộc kích thước:** AUC patch samecat_origBG 0,999 / 0,997 / 0,996, selfcond_origBG 0,979 / 0,984 / 0,979, diffcat_origBG 0,905 / 0,905 / 0,901; IoU giảm nhẹ ở samecat_origBG (0,95 → 0,89) nhưng ViT-B / S còn cao hơn ở selfcond_origBG. → khả năng định vị đến từ giám sát L_pix, không từ dung lượng backbone.
5. **Hàm ý:** giữ ViT-L làm mô hình chính (tổng quát + bền); ViT-B là phương án nhẹ (≈ 1/3,5 backbone, train 2,9 h) khi chỉ cần trong miền + định vị. Một seed; ViT-S best ở VE3 với val_loss vẫn giảm → có thể chưa hội tụ (LR giữ như ViT-L).

## Bảng 15: A2-pix theo LoRA rank (r = 4 · 8 · 16), 27/11
Nguồn test: r4 `hadinho0710/test-capd-a2pix-r4`; r8 `hoangha071005/test-capd-a2pix`; r16 `hoangha071005/test-capd-a2pix-r16`. Cùng A2-pix ViT-L/16 (GAP + BCE, pix_head + L_pix λ=1), cùng dữ liệu / split / LR / 3 VE, seed 42; chỉ đổi rank (alpha = rank, α/r = 1). LoRA trên 24 block × {qkv, proj, fc1, fc2} = 96 lớp; tham số LoRA = r × 393.216. Tiny dùng pooling `lse_full` (= logit ảnh g). Ngưỡng FPR5 τ = phân vị 95% z real trên val (native + processed) của VE best.

| | r = 4 | r = 8 (chính) | r = 16 |
|---|--:|--:|--:|
| Tham số train | 1.574.914 | 3.147.778 | 6.293.506 |
| Thời gian train T4 · VE best | 6,84 h · VE2 | ~6,8 h · VE2 | 7,15 h · VE2 |
| val_loss · val processed BA | 0,0115 · 99,43 | 0,0132 · 99,23 | **0,0072 · 99,58** |
| B-Free macro BA @0,5 / AUC (6 nhánh) | **96,63** / 0,9950 | 96,61 / 0,9958 | 95,77 / **0,9962** |
| B-Free mean case 1–5: BA / AUC / AP | **95,99** / 99,41 / 99,52 | 95,96 / 99,50 / 99,59 | 94,95 / **99,54 / 99,61** |
| Recall fake / real (mean 1–5) | **92,17** / 99,81 | 92,14 / 99,78 | 90,05 / **99,84** |
| F1 fake / real (mean 1–5) | 95,27 / **96,50** | **95,35** / 96,41 | 94,12 / 95,55 |
| selfcond BA / AUC | **97,51 / 0,9989** | 96,04 / 0,9985 | 92,50 / 0,9977 |
| selfcond_origBG BA / AUC | 82,83 / 0,9714 | **84,23** / 0,9766 | 82,80 / **0,9794** |
| samecat · samecat_origBG · diffcat · diffcat_origBG BA | 99,87 · 99,84 · 99,88 · 99,84 | 99,82 · 99,87 · 99,84 · 99,86 | 99,74 · 99,88 · 99,83 · 99,87 |
| **Tiny native BA / AUC / AP** | **91,71** / 0,9908 / 0,9925 | 90,30 / 0,9877 / 0,9901 | 89,14 / **0,9919 / 0,9928** |
| Tiny recall fake / real | **83,7** / 99,7 | 80,9 / 99,7 | 78,5 / **99,8** |
| τ (FPR5) | −5,37 | −5,40 | −5,78 |
| B-Free macro BA @FPR5 | 97,52 | **97,72** | 97,69 |
| selfcond_origBG BA @FPR5 | 91,82 | 92,35 | **93,07** |
| Tiny native · JPEG80 · resize256 BA @FPR5 | **95,00** · 91,87 · 91,10 | 94,73 · **92,74 · 92,20** | 94,64 · 91,94 · 87,99 |
| Định vị samecat_origBG AUC / IoU@0 | 0,998 / 0,932 | 0,999 / 0,948 | 0,999 / **0,962** |
| Định vị selfcond_origBG AUC / IoU@0 | 0,973 / 0,634 | **0,979 / 0,661** | 0,979 / 0,654 |
| Định vị diffcat_origBG AUC / IoU@0 | 0,905 / 0,630 | 0,905 / 0,637 | 0,904 / **0,643** |

Tiny 8 case (BA @0,5 / AUC), r4 · r8 · r16:
- native 91,71 / 0,9908 · 90,30 / 0,9877 · 89,14 / 0,9919
- fake JPEG96 91,57 / 0,9911 · 90,69 / 0,9882 · 89,66 / 0,9920
- all JPEG90 91,94 / 0,9918 · 91,33 / 0,9886 · 90,27 / 0,9924
- all JPEG80 90,46 / 0,9883 · 90,13 / 0,9856 · 89,69 / 0,9909
- resize256 83,86 / 0,9724 · 81,80 / 0,9714 · 81,13 / 0,9745
- resize560 91,70 / 0,9907 · 90,24 / 0,9891 · 88,49 / 0,9892
- blur σ=1 91,66 / 0,9885 · 91,00 / 0,9853 · 90,09 / 0,9911
- resize256 + JPEG96 83,91 / 0,9689 · 82,27 / 0,9679 · 81,69 / 0,9729

Tiny native theo generator (BA / AUC), r4 · r8 · r16: ADM 77,6/0,957 · 76,4/0,943 · 74,1/0,968; BigGAN 87,8/0,995 · 84,9/0,994 · 86,5/0,997; GLIDE 91,1/0,996 · 88,2/0,992 · 86,6/0,995; Midjourney 87,9/0,993 · 87,3/0,990 · 80,8/0,986; SD1.5 99,9/1,000 · 99,8/1,000 · 99,5/1,000; VQDM 97,8/0,999 · 95,9/0,999 · 97,1/0,999; Wukong 99,9/1,000 · 99,6/1,000 · 99,4/1,000.

B-Free mean case 1–5, precision fake / real: r4 99,78 / 93,94; r8 99,75 / 93,73; r16 99,82 / 92,17.

### Paired bootstrap ΔAUC so với r8 [CI 95 %], p
Tiny: 300 lần, phân tầng theo nhãn. B-Free: 200 lần, lấy mẫu theo coco_id.

| Benchmark | r4 − r8 | r16 − r8 |
|---|--:|--:|
| Tiny native | +0,0031 [0,0023; 0,0040] p<0,003 | +0,0042 [0,0030; 0,0054] p<0,003 |
| Tiny JPEG80 | +0,0027 [0,0019; 0,0039] p<0,003 | +0,0053 [0,0041; 0,0067] p<0,003 |
| Tiny resize256 | +0,0010 [−0,0001; 0,0024] p=0,11 | +0,0031 [0,0020; 0,0044] p<0,003 |
| B-Free selfcond | +0,0004 [0,0002; 0,0006] | −0,0009 [−0,0011; −0,0006] |
| B-Free selfcond_origBG | −0,0052 [−0,0064; −0,0039] | +0,0029 [0,0017; 0,0041] |

### Kết luận rank
1. **Rank gần như không quan trọng:** mọi chênh AUC ≤ 0,005; BA sau hiệu chỉnh FPR5 bằng nhau trong khoảng 0,4 điểm (B-Free 97,5–97,7; Tiny native 94,6–95,0); định vị như nhau (samecat_origBG AUC 0,998–0,999).
2. **r4 = r8 với một nửa tham số:** BA @0,5 tốt nhất (Tiny native 91,7, selfcond 97,5), AUC Tiny nhỉnh hơn r8 +0,003 (có ý nghĩa với mẫu test); chỉ kém ở selfcond_origBG (AUC −0,005).
3. **r16 xếp hạng tốt nhất nhưng hiệu chỉnh kém hơn:** AUC Tiny cao nhất (+0,004 đến +0,005), val_loss thấp nhất; nhưng BA @0,5 giảm (selfcond 92,5, Tiny 89,1) vì điểm fake ngoài miền bị kéo xuống, và sau FPR5 resize256 kém rõ (88,0 so với 92,2) → τ = −5,78 chuyển sang miền resize kém hơn.
4. Bootstrap chỉ phản ánh dao động mẫu test; mới một seed train, nên chênh khoảng 0,003–0,005 AUC chưa vượt được nhiễu seed. Cần `P0_s43` (r8, seed 43) để đối chiếu.
5. **Hàm ý:** giữ **r8 làm cấu hình chính** (mọi bảng / heatmap đã dùng); báo cáo r4 như phương án nhẹ tương đương; câu cho paper: "A2-pix không nhạy với rank LoRA trong khoảng 4–16".

### IoU định vị theo rank (27/11)
Từ `predictions_bfree.csv` (cột `loc_iou`, IoU@0 trên lưới 32×32: patch dự đoán s > 0 so với patch mask ≥ 0,5, bỏ qua patch mép 0 < m < 0,5), 10.158 ảnh fake mỗi nhánh origBG. Bootstrap 2.000 lần cho Δ so với r8.

| Nhánh | IoU r4 | IoU r8 | IoU r16 | Δ r4 − r8 [CI 95 %] | Δ r16 − r8 [CI 95 %] | % ảnh r16 > r8 |
|---|--:|--:|--:|--:|--:|--:|
| samecat_origBG (kiểu train) | 0,932 | 0,948 | **0,962** | −0,016 [−0,017; −0,016] | **+0,014** [0,013; 0,014] | 66 |
| selfcond_origBG | 0,634 | **0,661** | 0,654 | −0,027 [−0,031; −0,023] | −0,007 [−0,012; −0,002] | 43 |
| diffcat_origBG | 0,630 | 0,637 | **0,643** | −0,007 [−0,007; −0,006] | +0,006 [0,005; 0,007] | 59 |

- Tỉ lệ ảnh IoU ≥ 0,5: samecat 99,7 / 99,9 / 99,9; selfcond 68,5 / 70,8 / 69,3; diffcat 76,6 / 77,7 / 78,7 (r4 / r8 / r16).
- Theo diện tích mask (5–15 / 15–30 / > 30 %), samecat_origBG: r4 0,900 / 0,930 / 0,961; r8 0,922 / 0,947 / 0,972; r16 0,941 / 0,961 / 0,979 → rank cao giúp nhiều nhất ở mask nhỏ. selfcond_origBG mask > 30 %: r16 giảm (0,617 so với r8 0,684).
- **Nhận xét:** trên kiểu dữ liệu train, IoU tăng đều theo rank (0,932 → 0,948 → 0,962, có ý nghĩa), khác với phân loại (rank gần như không ảnh hưởng). Trên nhánh chưa thấy, r8 ≈ r16, r4 kém nhất. Một seed.
- **diffcat_origBG: IoU thấp một phần do ground truth.** Ảnh diffcat thay đổi cả pixel ngoài mask (276169: 11 % pixel ngoài mask đổi > 20, vùng đổi là một hình chữ nhật bao quanh vật); heatmap của cả 3 rank khoanh đúng vùng chữ nhật này, nên IoU so với mask đối tượng bị đánh giá thấp.
- Hình: `baselines/capd/heatmap/rank_27-11/heatmap_rank_A2pix.png` (ảnh đầu vào, ground truth, heatmap r4 / r8 / r16; 6 ảnh có IoU gần trung vị mỗi nhánh, cả 3 rank đều dự đoán fake), bản `_kem_anh_that` thêm cột ảnh COCO gốc; `iou_rank_A2pix.png` (biểu đồ IoU). Dữ liệu `loc_iou_r4_r8_r16.csv`, bản đồ `smaps.npz`, script `render.py`, `chart.py`.

## Bảng 16: A2-pix theo vị trí LoRA (24 block · 12 block cuối · 6 block cuối), 29/11
Nguồn test: last-6 `hadinho0710/output-test-a2pix-last6`; last-12 `hoangha071005/output-test-a2pix-last12`; 24 block (r8) `hoangha071005/test-capd-a2pix`; r4 `hadinho0710/test-capd-a2pix-r4`. Tất cả ViT-L/16, A2-pix (GAP + BCE, pix_head + L_pix λ=1), cùng dữ liệu / split / LR / 3 VE, seed 42, best VE2. last-6 / last-12 = LoRA r=8 chỉ ở block 19–24 / 13–24, block trước chạy `no_grad`. Ngưỡng FPR5 τ = phân vị 95% z real val (native + processed).

| | last-6 | last-12 | 24 block, r4 | **24 block, r8 (chính)** |
|---|--:|--:|--:|--:|
| Tham số train | 0,79M | 1,57M | 1,57M | 3,15M |
| Thời gian train T4 | **3,27 h** | 4,42 h | 6,84 h | ~6,8 h |
| val_loss · val processed BA | 0,0532 · 97,90 | 0,0266 · 98,75 | **0,0115 · 99,43** | 0,0132 · 99,23 |
| **B-Free macro BA @0,5 / AUC** | 88,74 / 0,9559 | 91,94 / 0,9767 | **96,63** / 0,9950 | 96,61 / **0,9958** |
| B-Free mean case 1–5 BA / AUC | 86,76 / 0,9473 | 90,42 / 0,9721 | **95,99** / 99,41 | 95,96 / **99,50** |
| selfcond BA / AUC | 79,2 / 0,955 | 89,1 / 0,990 | **97,5 / 0,999** | 96,0 / 0,9985 |
| **selfcond_origBG BA / AUC** | 58,4 / 0,785 | 64,0 / 0,871 | 82,8 / 0,971 | **84,2 / 0,977** |
| samecat · samecat_origBG · diffcat · diffcat_origBG BA | 98,7 · 98,6 · 98,9 · 98,7 | 99,6 · 99,6 · 99,8 · 99,5 | 99,9 · 99,8 · 99,9 · 99,8 | 99,8 · 99,9 · 99,8 · 99,9 |
| Real recall B-Free @0,5 | 98,79 | 99,78 | 99,81 | 99,78 |
| **Tiny native BA / AUC** | 90,44 / 0,980 | 90,51 / 0,988 | **91,71 / 0,991** | 90,30 / 0,988 |
| Tiny JPEG80 BA / AUC | 87,8 / 0,972 | 88,2 / 0,983 | **90,5 / 0,988** | 90,1 / 0,986 |
| Tiny resize256 BA / AUC | **86,7** / 0,972 | 85,3 / 0,974 | 83,9 / 0,972 | 81,8 / 0,971 |
| Tiny resize256 + JPEG96 BA / AUC | **85,3** / 0,967 | 84,0 / 0,969 | 83,9 / 0,969 | 82,3 / 0,968 |
| τ (FPR5) | −2,12 | −4,65 | −5,37 | −5,40 |
| B-Free macro BA @FPR5 | 90,08 | 93,91 | 97,52 | **97,72** |
| selfcond_origBG BA @FPR5 | 64,0 | 76,4 | 91,8 | **92,4** |
| Tiny native · JPEG80 · resize256 BA @FPR5 | 93,2 · 91,4 · 91,1 | 94,8 · 93,2 · 92,0 | **95,0** · 91,9 · 91,1 | 94,7 · **92,7 · 92,2** |
| Định vị samecat_origBG AUC / IoU@0 | 0,989 / 0,841 | 0,995 / 0,895 | 0,998 / 0,932 | **0,999 / 0,948** |
| Định vị selfcond_origBG AUC / IoU@0 | 0,872 / **0,215** | 0,910 / 0,286 | 0,973 / 0,634 | **0,979 / 0,661** |
| Định vị diffcat_origBG AUC / IoU@0 | 0,892 / 0,572 | 0,904 / 0,612 | 0,905 / 0,630 | 0,905 / **0,637** |

Tiny native theo generator (BA / AUC), last-6 · last-12 · r8: ADM 83,0/0,953 · 80,4/0,963 · 76,4/0,943; BigGAN 91,4/0,991 · 89,2/0,997 · 84,9/0,994; GLIDE 92,9/0,991 · 91,9/0,996 · 88,2/0,992; Midjourney **70,1/0,931 · 74,4/0,968** · 87,3/0,990; SD1.5 98,3/0,999 · 99,5/1,000 · 99,8/1,000; VQDM 98,3/0,999 · 98,4/0,999 · 95,9/0,999; Wukong 99,1/1,000 · 99,8/1,000 · 99,6/1,000.

### Kết luận vị trí LoRA
1. **LoRA cần có ở cả các block đầu.** Bỏ LoRA ở 12 / 18 block đầu làm B-Free macro AUC giảm 0,996 → 0,977 → 0,956; nhánh khó selfcond_origBG sụp (AUC 0,977 → 0,871 → 0,785; BA sau hiệu chỉnh 92,4 → 76,4 → 64,0) và định vị trên nhánh này gần như mất (IoU 0,66 → 0,29 → 0,22). Các nhánh inpaint (dấu vết rõ) vẫn ≥ 98,6 BA.
2. **Vị trí quan trọng hơn số tham số:** cùng 1,57M tham số, r4 trên 24 block hơn last-12 ở mọi chỉ số B-Free (macro AUC 0,995 so với 0,977; selfcond_origBG 0,971 so với 0,871) và định vị.
3. **Tiny gần như không đổi ở ảnh sạch** (AUC 0,980–0,991) nhưng Midjourney giảm mạnh (AUC 0,990 → 0,968 → 0,931). last-6 / last-12 có BA @0,5 ở resize256 cao hơn r8, chủ yếu do ngưỡng (τ lệch: −2,1 / −4,7 so với −5,4); sau hiệu chỉnh FPR5 r8 vẫn ≥.
4. **Diễn giải:** dấu vết inpaint tinh (selfcond_origBG: chỉ vài % pixel đổi) nằm ở đặc trưng cấp thấp của các block đầu; các block cuối của DINOv3 đã trừu tượng hoá nên LoRA ở đó không khôi phục được. Phù hợp giả thuyết ở mục thiết kế: cần chỉnh cả phần cấp thấp.
5. Giữ cấu hình chính **LoRA trên toàn bộ 24 block**. last-6 chỉ đáng dùng khi cần train nhanh (3,3 h) và chấp nhận mất nhánh khó. Một seed; chênh lệch ở đây lớn (0,02–0,19 AUC) nên vượt xa nhiễu seed dự kiến.
