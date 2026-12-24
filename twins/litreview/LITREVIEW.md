# Literature review: digital twins và physical AI

Ngày tìm: 2026-12-24. Bản 2, thay bản đầu cùng ngày. Dạng: narrative/integrative, có ghi lại cách tìm (`PROTOCOL.md`, `search.py` đến `search4.py`). Không phải systematic review.

## 0. Kết luận chính

1. **Hướng "trần lặp lại" (G1) hẹp hơn bản đầu đã viết.** Bản đầu bỏ sót nhiều bài. Khái niệm trần, trần cho *mức* glucose (kể cả trên đúng CGMacros), và cách tách phương sai người x điều trị đều đã có.
2. **Phần chưa thấy ai làm:** lấy một digital twin thật, chấm nó trên *hiệu ứng riêng của từng người* đo lặp lại, so với mức tối đa đạt được và với đối chứng "bệnh nhân trung bình".
3. **Điểm nghẽn là dữ liệu.** Chưa xác nhận được bộ nào vừa tải được, vừa ngẫu nhiên hoá, vừa lặp lại cùng điều trị, vừa đủ biến để chạy twin.
4. **Có thể phần cá nhân vốn đã nhỏ.** Bằng chứng trái chiều: huyết áp thì có, glucose sau ăn thì phần lớn là ít.

## 1. Cách tìm

| Vòng | Nguồn | Bài mới sau khi bỏ trùng tiêu đề |
|---|---|---|
| 1 | 43 query: arXiv, OpenAlex, PubMed | 1.157 |
| 2 | 20 query nhắm vào khoảng trống nghi ngờ | 205 |
| 3 | 38 query (thêm Europe PMC, tối đa 200 kết quả mỗi query) và lần trích dẫn hai chiều từ 20 bài gốc | 3.160 |
| 4 | 17 query kiểm tra độ mới của G1 và lần trích dẫn từ 11 bài gốc | 1.215 |
| **Tổng** | | **5.737** |

- **Lọc:** vòng 1 đọc hết tiêu đề. Vòng 3 và 4 lọc bằng từ khoá trước, rồi đọc khoảng 1.110 và 290 tiêu đề còn lại.
- **Đọc abstract:** khoảng 160 bài qua bốn vòng. **Đọc toàn văn hoặc một phần:** khoảng 25 bài.
- Thêm vài lượt tìm web, và tìm bộ dữ liệu trên DataCite, Zenodo, figshare, JAEB, CRAN.
- **Mức đọc:** T = phần lớn toàn văn; P = một số phần, hoặc tìm theo từ khoá trong toàn văn; A = chỉ abstract; S = số liệu lấy lại từ bài khác. Với bài mức A và S, bảng không nêu điểm yếu phương pháp.

## 2. Ma trận các bài chính

### 2.1 Kiểm định twin và dự đoán counterfactual

| Bài | Mức đọc | Nói gì | Còn thiếu gì (theo phần đã đọc) |
|---|---|---|---|
| Laudy 2026, DTCF (2604.01325) | T | Phân cấp kiểm định twin; đại lượng phụ thuộc copula giữa hai điều trị không kiểm định được từ dữ liệu, chỉ chặn được. Đề xuất test dựa trên crossover | Không có thí nghiệm nào, chỉ một ví dụ số |
| Cornish et al., Causal Falsification (2301.07210, JMLR nhận) | T/P | Không chứng nhận được twin đúng, chỉ bác bỏ được; test có kiểm soát sai lầm loại I với mẫu hữu hạn | Xét từng chuỗi can thiệp một, ở mức quần thể; không xét quan hệ giữa các can thiệp |
| Dadgostari & Nazemi 2026 (2607.21667) | P | Hệ có feedback: khớp trung bình và hiệp phương sai vẫn không đủ cho truy vấn phân phối | Minh hoạ trên hệ tổng hợp |
| Cao 2026 (2610.31706) | P | Tách phần dữ liệu hỗ trợ (doubly robust) và phần dựa vào cơ chế (tập giá trị theo độ lệch epsilon) | Mục tiêu là trung bình counterfactual; đánh giá bằng mô phỏng |
| Rovai 2026, WorldKernel (2606.10934) | P | Ma trận moment bậc hai giữa các "thế giới" phải PSD, dùng SDP để chặn counterfactual | Outcome nhị phân, marginal coi như đã biết |
| Li et al. 2026, T1D decision quality (2610.30577) | P | RMSE tốt không có nghĩa xếp hạng điều trị tốt. Baseline "bệnh nhân trung bình" có RMSE tệ nhất nhưng đứng thứ 2 về xếp hạng (Spearman 0,766) | 30 bệnh nhân **ảo**; chấm trên glucose không nhiễu |
| Iyer 2026 (2611.22537) | P | Dự báo quá khứ tốt có thể đi kèm trả lời sai về hành động mới | Ba môi trường sinh ra bằng máy |
| Gu et al. 2026, P3 (2610.09194) | P | Hỏi đúng câu "dự báo có hơn trung bình quần thể không"; khoảng 95% chứa 0 | Dự báo quan sát, không phải hiệu ứng điều trị |
| Ibrahim et al. 2026 (Front. Endocrinol.) | P | Trên người thật: LSTM có sai số thấp vẫn có thể "mù" với insulin | Kiểm tra chiều đáp ứng theo liều, không có đáp án quan sát được cho từng người; 13 và 12 người |
| Vallée 2026; Freeman et al. 2026; Farzi et al. 2026 | A | Cùng kêu gọi kiểm định vượt ra ngoài độ chính xác dự báo | không đánh giá |
| Sel et al. 2025 (npj Digit. Med.) | A | Tổng quan VVUQ cho twin y tế | không đánh giá |

### 2.2 Hiệu ứng cá nhân: giới hạn lý thuyết và dữ liệu lặp

| Bài | Mức đọc | Nói gì |
|---|---|---|
| Tao et al. 2026 (2605.05051) | P | Không thể có prediction set distribution-free, không tầm thường cho hiệu ứng cá nhân |
| Zhang & Richardson 2025 (2506.07469) | P | Chặn sharp cho phân phối hiệu ứng cá nhân |
| Bodik et al. 2025 (2507.12581) | A | Đưa tương quan giữa hai outcome tiềm năng vào làm tham số để khoảng dự đoán hẹp lại |
| Wu & Mao 2026 (JRSS-B) | A | Dùng nhiều thử nghiệm để nhận dạng phân phối chung, với giả định transportability |
| Sundström et al. 2023 (JAMA) | A | 280 người, 1.468 đợt điều trị, 4 thuốc huyết áp, có lặp. Đáp ứng khác nhau giữa người với người (P<0,001); chọn thuốc theo cá nhân có thể hạ thêm 4,4 mmHg |
| Ma et al. 2021, WE-MACNUTR | A | N-of-1 với hai chế độ ăn, 3 chu kỳ, 30 người, có CGM |
| Merlo et al. 2026 | P | Crossover lặp, 12 người. Không phát hiện khác biệt cá nhân ở net iAUC, nhưng **có** ở glucose mao mạch ngay sau khi tập (độ lệch chuẩn người x điều trị 1,1 so với 0,8 mmol/L trong người; r = 0,66). Bản trước ghi thiếu vế sau |
| Giosuè et al. 2026 | A | 102 người T2D ăn cùng bữa sáng 2 lần; ICC của đỉnh glucose 0,69 |
| Daanje et al. 2023, RepEAT | A | Thiết kế 3 chu kỳ x 3 tuần, 53 người hoàn thành |
| Huang et al. 2026 (tế bào) | A | Ý tương tự ở virtual cell: mô hình giữ hiệu ứng chung nhưng làm mất phần riêng theo bối cảnh |

### 2.3 Đối thủ gần nhất của G1

| Bài | Mức đọc | Đã làm gì | Chưa làm gì (theo phần đã đọc) |
|---|---|---|---|
| **Villa-Tamayo et al. 2026** (IFAC J. Syst. Control) | T | Twin T1D trên 72 người. Twin của hai tuần k dự đoán chỉ số glucose của hai tuần k+1 dưới liệu trình đề xuất; trên 435 lần chuyển, sai lệch trung bình nằm trong biên tương đương (TIR lệch 2,5 điểm, biên 3) | Chỉ kiểm tra sai lệch *trung bình cả nhóm*. Không có đối chứng "không đổi gì" hay bệnh nhân trung bình, không báo cáo độ khớp từng người, không có trần lặp lại. Liệu trình không ngẫu nhiên hoá; bài không nêu cách xử lý việc một người góp nhiều lần chuyển. Tác giả thừa nhận twin có xu hướng đoán lợi ích cao hơn thực tế |
| Villa-Tamayo et al. 2024 | A | Replay một thử nghiệm crossover, 64 cặp người/chế độ. Bốn chỉ số đạt tương đương, time-below-range không đạt | không đánh giá. Abstract chỉ báo cáo mức nhóm |
| **Zhao 2026** (rs-11558064) | P | Trần lặp lại trên chính các bữa sáng CGMacros: ρ = 0,799 (0,702-0,867); mô hình đạt 0,54 phần phương sai tin cậy được | Trần cho *mức* đáp ứng. Bài nói rõ không đưa ra kết luận nhân quả. Không có hiệu giữa hai điều trị, không có twin |
| Mendes-Soares et al. 2019 | S | Dùng tương quan bữa ăn lặp R = 0,66 làm trần cho mô hình cá nhân hoá | không đánh giá |
| **Koyun 2026** (2611.05907) | P | Đối chứng "giấu tên can thiệp" cho simulator thử nghiệm; có trần nhiễu cho *hiệu giữa hai nhánh* (độ tin cậy 0,906) | Đơn vị là nhánh thử nghiệm, không phải từng người |
| Huang 2026 (2612.35243) | P | Trần phụ thuộc cách lặp: chia đôi cùng một lần chạy là lặp giả. Lặp thật cho trần thấp hơn, khác phòng thí nghiệm thì mất hơn nửa | Chỉ dữ liệu tế bào |
| Buckner et al. 2026 | P | Thiết kế đo lặp thay đổi: tách phương sai thay đổi thành khác biệt thật và nhiễu, có công thức độ tin cậy | Dùng để chọn phép đo và cỡ mẫu, không chấm mô hình dự đoán |
| Zhao et al. 2026 (2612.26425) | P | Robot: dùng độ khớp giữa hai lần chạy thật làm trần cho world model | Trần cho kết quả từng lần chạy, không phải cho hiệu giữa hai policy |
| Chetty et al. 2026 (2611.03938) | P | So "digital twin" với 37 RCT, trừ nhiễu lấy mẫu khỏi sai số | Đơn vị là chương trình đào tạo, không phải từng người |
| Hilders et al. 2026 | P | Twin nằm sấp trong ICU; viết thẳng rằng hiệu ứng cá nhân không đối chiếu được với đáp án thật, nên kiểm định gián tiếp | Không có đo lặp |
| Koopsen et al. 2023 | A | Twin tim, 45 bệnh nhân CRT: thay đổi do tạo nhịp ảo tương quan r = 0,62 với đáp ứng thật | không đánh giá |

### 2.4 Thống kê về đáp ứng cá nhân

| Bài | Mức đọc | Nói gì |
|---|---|---|
| Senn 2015; Senn et al. 2010 | P; A | Muốn thấy tương tác người x điều trị thì phải lặp ở mức từng người. Phần lớn thử nghiệm không làm được |
| Gewandter et al. 2019 | A | Fentanyl, crossover nhiều đợt: có tương tác ở 3 trên 4 thử nghiệm |
| Goltz et al. 2017, 2019 | A | Crossover lặp về cảm giác thèm ăn: đáp ứng hai lần tương quan 0,44-0,86, có tương tác |
| Plöderl & Hengartner 2019; Maslej et al. 2021 | A | Thuốc chống trầm cảm: phương sai nhánh thuốc không lớn hơn giả dược, dư địa cá nhân hoá có vẻ nhỏ. Maslej nhấn mạnh kết quả này không loại trừ khác biệt cá nhân |
| Kuß et al. 2023; Brockmeyer et al. 2026 | A | Đái tháo đường típ 2 (174 thử nghiệm) và LDL-C: tiềm năng cá nhân hoá khiêm tốn |
| Della Corte et al. 2026 | A | 382 người, 9 món: đáp ứng cá nhân dự đoán được bằng glucose tham chiếu nhân GI trung bình, sai số không vượt dao động đo lại. Tác giả coi là bằng chứng chống lại hiệu ứng món ăn riêng từng người |
| Zhang K. et al. 2025; Toumi & Salathé 2026 | A | Độ nhạy glucose của mỗi người ổn định. Đây là đặc điểm *mức*, không phải tương tác với món ăn |
| Efthimiou et al. 2023; Kuhlemeier et al. 2024; Ashouri & Henderson 2025 | A | Cách chấm dự đoán hiệu ứng cá nhân từ RCT không lặp |
| Bouvier et al. 2026 (2608.06002); Galanter et al. 2024 | P; A | Giới hạn trên của khả năng phân biệt, và của lợi ích cá nhân hoá, tính theo hiệp biến hoặc số liệu tổng hợp |
| Lage-Castellanos et al. 2019; Maier et al. 2026; Tan 2026 | A | Lý thuyết trần nhiễu trong fMRI và tế bào. Nhiều cách ước lượng đang dùng cho kết quả lệch |
| Islam et al. 2026, DINIRS (2608.26915) | P | Twin hỗ trợ hô hấp: c-for-benefit 0,621, sang dữ liệu ngoài còn 0,575 |

**Không dùng:** bản JAMA Psychiatry 2019 về thuốc chống trầm cảm (10.1001/jamapsychiatry.2019.4815) đã bị rút. Bản thay thế là Maslej et al. 2021 ở trên.

### 2.5 Robot và physical AI

| Bài | Mức đọc | Nói gì |
|---|---|---|
| Zhao et al. 2026, Correlation Is Not Agreement (2612.26425) | P | World model xếp hạng policy đúng hoàn toàn nhưng sai 46% phán quyết từng lần chạy. Closed-loop khớp 48-52%, trong khi hai lần chạy thật lặp lại chỉ khớp nhau 71,4% (khoảng 95%: 55,6-86,5) |
| GigaWorld 2026; PolaRiS 2025; SIMPLER (Li et al.); Kadian et al. 2019 | A | Chấm simulator hoặc world model bằng tương quan với robot thật |
| Badithela et al. 2025; Mahboob et al. 2026; Chen & Weng 2026; Tangri & Calliess 2026 | A; Chen & Weng: P | Certificate từ sim sang thật bằng prediction-powered inference hoặc betting |
| Mittal & Gupta 2026 (2610.35877) | P | Đổi policy làm hỏng coverage của conformal; sửa bằng trọng số |
| Chen et al. 2026, TwinWM (2612.08422) | A | Lấy twin làm "đáp án" cho hành động counterfactual chưa từng chạy trên robot thật |
| Zhang et al. 2026 (2608.11601) | A | World model lái xe: dự đoán theo hành động khác với counterfactual thật sự |
| MiraBench (2605.29360); WorldSimProbe (2608.09298) | A | Hình đẹp không có nghĩa là làm đúng theo hành động; các world model thiên về dự đoán thành công |
| SC3-Eval (2606.18610); Wang et al. 2026 (2606.10366) | A | Tiếp tục chấm bằng tương quan sim-thật (SC3-Eval báo 0,929) |
| PhAIL (2612.16633) | P | 3.800 lần chạy robot thật; bảng xếp hạng simulator tương quan yếu với thực tế (Kendall 0,42-0,50) |
| Gläßer et al. 2026 (2611.12804); Anwar et al. 2025 (2502.09829) | P; A | Cách thiết kế và chọn lần chạy robot thật khi kết quả có tính ngẫu nhiên |

### 2.6 Medical world models

| Bài | Mức đọc | Nói gì |
|---|---|---|
| Koyun 2026 (2611.05907) | P | Simulator học từ registry không có kỹ năng can thiệp; mô hình ngôn ngữ lớn có một ít |
| Qi & Xiong 2026 (2610.05198) | P | Hai world model dự đoán giống hệt nhau vẫn có thể khác nhau về tỉ lệ người bị hại; chỉ chặn được, không nhận dạng được |
| Yang 2026 (2611.10888); Konz et al. 2026 (2612.31082) | A | Khung năm mức cho twin trong phát triển thuốc; world model sinh lý cần mô hình hoá cả cách quan sát |
| Wang H. et al. 2026, Didymos | A | Twin ICU: đáp ứng mô phỏng khớp 8 trên 9 hiệu số *quan sát* |

## 3. Tổng hợp

**Điểm đồng thuận.** Ở cả y tế lẫn robot, nhiều nhóm độc lập cùng kết luận: dự báo giỏi hoặc tương quan cao chưa đủ để tin câu trả lời "nếu làm khác đi" (2610.30577, 2611.22537, 2612.26425, 2611.05907, Ibrahim et al.). Chỉ nói lại điều này thì không còn mới.

**Các mâu thuẫn đáng chú ý**
1. *Có gì để cá nhân hoá không?* Có, với huyết áp (Sundström), fentanyl (Gewandter), thèm ăn (Goltz). Ít hoặc không thấy, với glucose sau ăn (Della Corte, phần iAUC của Merlo, pilot ở mục 5) và thuốc chống trầm cảm. Các nghiên cứu tỉ số phương sai chỉ là bằng chứng gián tiếp; crossover lặp mới trả lời trực tiếp.
2. *"Ổn định theo người" nghĩa là gì?* Nhiều bài báo tính ổn định của *mức* glucose. Điều đó không cho biết *hiệu ứng* của can thiệp có khác nhau giữa người với người hay không. Hai đại lượng này dễ bị lẫn.
3. *Twin có cần cá nhân hoá không?* Thử nghiệm của Kovatchev et al. (72 người) báo time-in-range tăng từ 72% lên 77%, và Villa-Tamayo 2026 báo dự đoán khớp thay đổi thật. Nhưng ở 2610.30577, mô hình bệnh nhân trung bình xếp hạng điều trị gần ngang twin cá nhân (trên người ảo). Trong các phần đã đọc, chưa bên nào tách riêng phần cá nhân trên người thật.
4. *Robot:* các bài báo tương quan cao với robot thật, còn 2612.26425 cho thấy tương quan che mất sai số từng lần chạy.

## 4. Các khoảng trống

| | Khoảng trống | Cạnh tranh | Nhận định |
|---|---|---|---|
| G1 | **Twin đạt bao nhiêu phần của hiệu ứng cá nhân có thể dự đoán được?** Trên người thật, đo lặp dưới nhiều điều trị | Trung bình đến cao | Còn mở, đã thu hẹp; phụ thuộc dữ liệu |
| G2 | Nhận dạng và chặn counterfactual cho twin | Rất đông: DTCF, 2610.31706, 2607.21667, WorldKernel, 2605.05051, 2610.05198 | Tránh, lại gần bài S&C |
| G3 | Certificate từ sim sang thật cho robot | Đông: ít nhất 4 bài | Tránh |
| G4 | Benchmark mới cho world model robot | Rất đông, cần robot thật | Tránh |

**Phần nào của G1 không còn mới:** khái niệm trần; trần cho mức glucose; tách phương sai người x điều trị; công thức độ tin cậy của thay đổi; đối chứng giấu can thiệp ở mức thử nghiệm. Nếu bài chỉ ghép các công thức này thì đóng góp yếu.

**Phần chưa thấy trong phạm vi đã tìm:**
- (a) chấm twin thật trên hiệu ứng riêng từng người, có đo lặp làm chuẩn;
- (b) suy luận thống kê cho phần twin đạt được khi trần gần 0. Lúc đó tỉ số "twin / trần" không ổn định, nên cần một đại lượng khác, ví dụ mức cải thiện so với bệnh nhân trung bình;
- (c) trần khớp với kiểu lặp (cùng đợt hay khác đợt) cho người, như Huang 2026 đã làm cho tế bào.

Đây là kết luận từ phạm vi tìm này, không phải bằng chứng rằng không ai làm.

## 5. Thử tính khả thi trên CGMacros

`pilot/`, dữ liệu tải từ PhysioNet, SHA256 khớp.
- 6 loại bữa sáng chuẩn, 45 người, 426 bữa. 173 ô người x bữa có đủ 2 lần; 44 người có ít nhất 2 loại bữa được lặp.
- Với 4 bữa chính, iAUC 2 giờ, cảm biến Libre, n = 41. Độ lệch chuẩn: giữa người 51,3; người x bữa 13,4; giữa hai lần lặp 27,3 (mg/dL x giờ).
- Phần ổn định của hiệu ứng cá nhân, trong một lần đo: **0,19 (khoảng bootstrap 95%: -0,10 đến 0,40)**. Dexcom cũng cho 0,19 (-0,08 đến 0,39).

Đọc là: người khác nhau rất nhiều về *mức* glucose, nhưng khác biệt ổn định về *hiệu ứng* của bữa ăn thì nhỏ và chưa tách được khỏi 0. Nếu đúng, một twin có thể trông rất "cá nhân" chỉ nhờ đoán đúng mức nền.

**Hạn chế của pilot:** thứ tự bữa gần như giống nhau ở mọi người, tức không ngẫu nhiên hoá, nên loại bữa lẫn với ngày; mỗi ô chỉ có 2 lần; nhiều tổ hợp chỉ số đã được tính (12 dòng), không hiệu chỉnh; chưa chạy twin nào.

Kết quả này cùng hướng với Della Corte et al. 2026, và không mâu thuẫn với ρ = 0,799 của Zhao 2026: ρ đó đo *mức*, chủ yếu là khác biệt giữa người và giữa bữa.

## 6. Dữ liệu có thể dùng

| Bộ | Ngẫu nhiên hoá | Lặp cùng điều trị | Tải được? | Dùng cho twin? |
|---|---|---|---|---|
| CGMacros | Không | Có, 2 lần | Có, đã tải | Một phần: có bữa ăn và CGM, người không tiêm insulin theo bơm |
| AIDE T1D (NCT04016662), 82 người | Có, 3 đợt x 12 tuần | Không. Đợt kéo dài 12 tuần sau đó do người bệnh tự chọn chế độ | Công khai trên JAEB, phải điền tên, email và đồng ý điều khoản; **chưa tải** | Có thể; chưa xem các biến |
| FLAIR (NCT03040414), 113 người | Có, 2 đợt x 12 tuần | Không | Như trên; **chưa tải** | Có thể; chưa xem các biến |
| Gói R replicateBE | Có, crossover lặp 4 đợt | Có | Có | Không: dữ liệu dược động học ẩn danh, một phần là mô phỏng. Chỉ để thử phép ước lượng |
| Rice vs wheat (Zenodo 25549358), 68 người | Crossover; chưa kiểm tra ngẫu nhiên hoá | Chưa thấy | Công khai | Chưa kiểm tra |
| Hutchins (Mendeley 3m82byt9s3), 15 người | Có | Chưa thấy | Trang chặn tải tự động | Chưa kiểm tra |
| Merlo; Giosuè; WE-MACNUTR; Kovatchev | Khác nhau | Khác nhau | Phải xin tác giả | - |
| Sundström (JAMA); RepEAT; Hengist | Sundström có | Có | **Chưa kiểm tra** | - |

AIDE và FLAIR không lặp lại điều trị. Chia một đợt 12 tuần thành hai nửa là lặp giả theo nghĩa của Huang 2026, nên chỉ cho một trần lạc quan.

## 7. Kill test cho G1

1. **Độ mới:** qua, trong phạm vi đã tìm. Đã đọc toàn văn Villa-Tamayo 2026: bài chỉ xét sai lệch trung bình cả nhóm, không so với bệnh nhân trung bình trên từng người.
2. **Dữ liệu:** **chưa qua.** Cần một bộ ngẫu nhiên hoá, có lặp, đủ biến cho twin; hoặc chấp nhận AIDE/FLAIR với trần lạc quan và nói rõ.
3. **Độ mạnh:** qua, có điều kiện (`../power/RESULTS.md`). Với rho = 0,19, twin tốt và đúng thang đo thắng được bệnh nhân trung bình (độ mạnh từ 0,80) ở thiết kế kiểu CGMacros và crossover lặp 110 người; AIDE và FLAIR cần rho khoảng 0,3 trở lên. So với bệnh nhân trung bình không cần đo lặp.
4. **Robot:** tìm theo từ khoá trong 2612.26425 không thấy lời công bố dữ liệu chạy lặp của bài. RoboArena có công bố dữ liệu nhưng chưa kiểm tra có lần chạy lặp từ cùng trạng thái đầu không. Tạm bỏ nhánh robot khỏi G1.

## 8. Ảnh hưởng tới bài S&C đã nộp

WorldKernel (2606.10934, tháng 6/2026) chưa được cite trong bài S&C. Trùng ý dùng tính PSD của moment bậc hai giữa các can thiệp để chặn counterfactual. Khác: họ xét outcome nhị phân với marginal đã biết; trong phần đã đọc không có hiệp biến, ước lượng từ mẫu hữu hạn hay certificate đối ngẫu. Nên thêm vào Related work khi có vòng revise. Cũng nên xem lại 2610.05198, 2610.31706 và 2607.21667 khi viết Related work.

## 9. Hạn chế của review này

- Một lượt lọc, không có người thứ hai kiểm tra độc lập. Vòng 3 và 4 lọc bằng từ khoá trước khi đọc tiêu đề, nên có thể sót bài dùng thuật ngữ khác.
- Semantic Scholar bị chặn (HTTP 429). Trích dẫn xuôi bị giới hạn 100 bài mỗi bài gốc, nên thiếu nhiều với SIMPLER (914), Kadian (385), Senn 2015 (231), Sel (213).
- Đa số bài chính là preprint năm 2026, chưa bình duyệt.
- Không lấy được toàn văn: Villa-Tamayo 2024, Mendes-Soares 2019, Sundström 2023, Hengist. Các bài này chỉ dựa vào abstract hoặc số liệu dẫn lại.
- Query arXiv "n-of-1" trả về 16.166 kết quả không liên quan và bị loại khỏi phần đọc tiêu đề.

## 10. Tài liệu tham khảo

Metadata lấy từ arXiv API và OpenAlex, không gõ tay.

- Aaron Hengist, Jude Anthony Ong, Katherine McNeel, et al. (2024). Imprecision nutrition? Intraindividual variability of glucose responses to duplicate presented meals in adults without diabetes. American Journal of Clinical Nutrition. doi:10.1016/j.ajcnut.2024.10.007.
- Aaron R. Caldwell, David B. Allison, Andrew William Brown, et al. (2025). Concerns regarding the standard deviation of individual responses for assessing treatment response heterogeneity. Journal of Applied Physiology. doi:10.1152/japplphysiol.00485.2025.
- Abhishek Kadian, Joanne Truong, Aaron Gokaslan, et al. (2019). Sim2Real Predictivity: Does Evaluation in Simulation Predict Real-World Performance?. arXiv:1912.06321.
- Abrar Anwar, Rohan Gupta, Zain Merchant, et al. (2025). Efficient Evaluation of Multi-Task Robot Policies With Active Experiment Selection. arXiv:2502.09829.
- Agustín Lage‐Castellanos, Giancarlo Valente, Elia Formisano, Federico De Martino (2019). Methods for computing the maximum performance of computational models of fMRI responses. PLoS Computational Biology. doi:10.1371/journal.pcbi.1006397.
- Ahmed Ibrahim, Ameen Banjar, Simon Harper, et al. (2026). Forecasting accuracy is not enough: safety-oriented evaluation of neural digital twins prior to in-silico insulin and carbohydrate intervention in type 1 diabetes. Frontiers in Endocrinology. doi:10.3389/fendo.2026.1958918.
- Aishwarya Mandyam, Jason Meng, Ge Gao, et al. (2025). PERRY: Policy Evaluation with Confidence Intervals using Auxiliary Data. arXiv:2507.20068.
- Alena Kuhlemeier, Thomas F. Jaki, Katie A. Witkiewitz, et al. (2024). Validation of predicted individual treatment effects in out of sample respondents. Statistics in Medicine. doi:10.1002/sim.10187.
- Alexandre Vallée (2026). Validating medical digital twins for clinical decision support: beyond predictive accuracy. JAMIA Open. doi:10.1093/jamiaopen/ooag160.
- Alicem Koyun (2026). Does Your Trial Simulator Know What the Drug Does? An Intervention-Blind Test of Interventional Validity on 7,207 Registered Trials. arXiv:2611.05907.
- Annalisa Giosuè, Roberta Testa, Giovanna D’Abbronzo, et al. (2026). Reproducibility of continuous glucose monitoring-derived postprandial glucose features and their association with glycemic control in type 2 diabetes. Nutrition and Diabetes. doi:10.1038/s41387-026-00435-9.
- Apurva Badithela, David Snyder, Lihan Zha, et al. (2025). Reliable and Scalable Robot Policy Evaluation with Imperfect Simulators. arXiv:2510.04354.
- Arhan Jain, Mingtong Zhang, Kanav Arora, et al. (2025). PolaRiS: Scalable Real-to-Sim Evaluations for Generalist Robot Policies. arXiv:2512.16881.
- Aude Maier, Lucas Gruaz, Martin Schrimpf, Johanni Brea (2026). Accuracy of Noise Ceiling Estimators for Brain Scores. arXiv:2611.32792. [Accepted at NeurIPS 2026. 35 pages, 3 figures, 4 tables]
- Ayush Gaggar, Jared Berry, Todd D. Murphey (2026). Does Your World Model Know Actions Have Consequences?. arXiv:2611.15048.
- Ayush Mittal, Dhruv Gupta (2026). Calibrated for Which Policy? Conformal Uncertainty for Fixed World Models Under Intervention. arXiv:2610.35877.
- Boris P. Kovatchev, Patricio H. Colmegna, Jacopo Pavan, et al. (2025). Human-machine co-adaptation to automated insulin delivery: a randomised clinical trial using digital twin technology. npj Digital Medicine. doi:10.1038/s41746-025-01679-y.
- Chen Chen, Chaonan Ji, Hanzhuo Huang, et al. (2026). A Twin Knows What Pixels Don't: Video Generators as Physically Grounded Robot World Models. arXiv:2612.08422.
- Chongguang Tao, Zheng Zhou, Yuhong Yang (2026). Impossibility of Distribution-Free Predictive Inference for Individual Treatment Effects. arXiv:2605.05051.
- Cong Cao (2026). Where the Data End and the Mechanism Begins: Doubly Robust Causal Digital Twins for Treatment Strategies. arXiv:2610.31706.
- Elias Gläßer, Gülhan Şikaroğlu, Pavlo Kupyn, et al. (2026). Benchmarking Real-World Robotic Manipulation through Stochastic Challenges. arXiv:2611.12804. [Accepted at the 10th Conference on Robot Learning (CoRL 2026). 15 pages, 3 figures]
- Fabio Rovai (2026). WorldKernel: A World Model is the Coupling Kernel of Admissible Possible Worlds. arXiv:2606.10934.
- Faraz Dadgostari, Neda Nazemi (2026). Equilibrium Causal Digital Twins: Validation, Transport, and Identification Limits. arXiv:2607.21667.
- Fernanda Reistenbach Goltz, Alice Emily Thackray, Greg Atkinson, et al. (2019). True Interindividual Variability Exists in Postprandial Appetite Responses in Healthy Men But Is Not Moderated by the FTO Genotype. Journal of Nutrition. doi:10.1093/jn/nxz062.
- Fernanda Reistenbach Goltz, Alice Emily Thackray, James A. King, et al. (2017). Interindividual Responses of Appetite to Acute Exercise: A Replicated Crossover Study. Medicine & Science in Sports & Exercise. doi:10.1249/mss.0000000000001504.
- Florie Bouvier, Etienne Peyrot, Francois Petit, Raphaël Porcher (2026). Evaluating the influence of treatment-effect heterogeneity on discrimination. arXiv:2608.06002.
- Garud Iyengar, Yu-Shiou Willy Lin, Kaizheng Wang (2025). Model-Free Assessment of Simulator Fidelity via Quantile Curves. arXiv:2512.05024. [Accepted to NeurIPS 2026]
- Giacomo Cappon, Martina Vettoretti, Giovanni Sparacino, et al. (2023). ReplayBG: A Digital Twin-Based Methodology to Identify a Personalized Model From Type 1 Diabetes Data and Simulate Glucose Concentrations to Assess Alternative Therapies. IEEE Transactions on Biomedical Engineering. doi:10.1109/TBME.2023.3286856.
- GigaWorld Team, Angyuan Ma, Boyuan Wang, et al. (2026). GigaWorld-1: A Roadmap to Build World Models for Robot Policy Evaluation. arXiv:2607.02642.
- Han Wang, Kaisheng Ye, Huaguo Yuan, et al. (2026). A generative digital twin forecasts and simulates intensive care patients without task labels. Research Square. doi:10.21203/rs.3.rs-11382527/v1.
- Helena Mendes‐Soares, Tali Raveh-Sadka, Shahar Azulay, et al. (2019). Assessment of a Personalized Approach to Predicting Postprandial Glycemic Responses to Food Among Individuals Without Diabetes. JAMA Network Open. doi:10.1001/jamanetworkopen.2018.8102.
- Jennifer S. Gewandter, Michael P. McDermott, Hua He, et al. (2019). Demonstrating Heterogeneity of Treatment Effects Among Patients: An Overlooked but Important Step Toward Precision Medicine. Clinical Pharmacology & Therapeutics. doi:10.1002/cpt.1372.
- Jiaru Zhang, Can Cui, Yi Xu, et al. (2026). How Can Driving World Models Do Counterfactual Prediction?. arXiv:2608.11601.
- Jingyuan Yang (2026). Digital Twins for Clinical Development: A Five-Level Framework from Prognostic Adjustment to In-Silico Trials. arXiv:2611.10888.
- Jinsong Tan (2026). Correcting Split-Sample Skill Scores for a Noisy Baseline. arXiv:2612.06889.
- Johan Sundström, Lars Lind, Shamim Nowrouzi, et al. (2023). Heterogeneity in Blood Pressure Response to 4 Antihypertensive Drugs: A Randomized Clinical Trial. JAMA. doi:10.1001/jama.2023.3322.
- Juraj Bodik, Yaxuan Huang, Bin Yu (2025). Cross-World Assumption and Refining Prediction Intervals for Individual Treatment Effects. arXiv:2507.12581.
- Kaan Sel, Andrea J. Hawkins-Daarud, Anirban Chaudhuri, et al. (2025). Survey and perspective on verification, validation, and uncertainty quantification of digital twins for precision medicine. npj Digital Medicine. doi:10.1038/s41746-025-01447-y.
- Karen W. Della Corte, Jennie Cecile Brand-Miller, Thomas M. S. Wolever, Dennis Della Corte (2026). Individual glycemic responses scale predictably with the glycemic index: evidence against person-specific food effects. American Journal of Clinical Nutrition. doi:10.1016/j.ajcnut.2026.101363.
- Karthik Iyer (2026). Testing World Models on Actions They Have Never Seen: Evidence from Stores, a Clinic and Carts. arXiv:2611.22537.
- Katie Hutchins, James A. Betts, Dylan Thompson, et al. (2025). Continuous glucose monitor overestimates glycemia, with the magnitude of bias varying by postprandial test and individual – a randomized crossover trial. American Journal of Clinical Nutrition. doi:10.1016/j.ajcnut.2025.02.024.
- Ke Liu, Mengxuan Li, Yanyi Bao, et al. (2026). Medical world models: representing medical states, modelling clinical dynamics and guiding intervention policies. arXiv:2606.16721.
- Ke Zhang, Yuanqing Fu, Wanglong Gou, et al. (2025). Quantification of personalized glycemic sensitivity to food and its potential for precision nutrition in a series of n-of-1 trials. American Journal of Clinical Nutrition. doi:10.1016/j.ajcnut.2025.04.015.
- Mahsa Ashouri, Nicholas C. Henderson (2025). Evaluating and Testing for Actionable Treatment Effect Heterogeneity. arXiv:2503.04093.
- Marouane Toumi, Marcel Salathé (2026). Short-term postprandial glucose monitoring reveals stable traits from noisy free-living meals. medRxiv. doi:10.64898/2026.09.14.26362991.
- Marta M. Maslej, Toshi A. Furukawa, Andrea Cipriani, et al. (2021). Individual Differences in Response to Antidepressants: A Meta-analysis of Placebo-Controlled Randomized Clinical Trials. JAMA Psychiatry. doi:10.1001/jamapsychiatry.2020.4564.
- Martin Plöderl, Michael Pascal Hengartner (2019). What are the chances for personalised treatment with antidepressants? Detection of patient-by-treatment interaction with a variance ratio meta-analysis. BMJ Open. doi:10.1136/bmjopen-2019-034816.
- María F. Villa-Tamayo, Gaspard Vauchaussade, Jacopo Pavan, et al. (2026). Retrospective validation of digital twin therapy recommendations for type 1 diabetes using free-living data. IFAC Journal of Systems and Control. doi:10.1016/j.ifacsc.2026.100435.
- María F. Villa-Tamayo, Patricio H. Colmegna, Marc D. Breton (2024). Validation of the UVA Simulation Replay Methodology Using Clinical Data: Reproducing a Randomized Clinical Trial. Diabetes Technology & Therapeutics. doi:10.1089/dia.2023.0595.
- Maximilian Brockmeyer, Georg Wolff, Eda Senyurt, et al. (2026). The precision medicine potential of LDL-C-lowering therapies for cardiovascular prevention: a meta-analysis. BMC Cardiovascular Disorders. doi:10.1186/s12872-026-07170-0.
- Md Fantacher Islam, Jarrod Mosier, Vignesh Subbian (2026). A Digital Twin for Individualized Treatment Effects of Non-Invasive Respiratory Support Strategies (DINIRS). arXiv:2608.26915.
- Michael Vollenweider, Peter Bühlmann (2026). Signal, Bounds, and Baselines: Principles for Evaluating Virtual Cell Perturbation Models. bioRxiv (Cold Spring Harbor Laboratory). doi:10.64898/2026.04.20.719650.
- Monique Daanje, Els Siebelink, Frank Vrieling, et al. (2023). Are postprandial glucose responses sufficiently person-specific to use in personalized dietary advice? Design of the RepEAT study: a fully controlled dietary intervention to determine the variation in glucose responses. Frontiers in Nutrition. doi:10.3389/fnut.2023.1281978.
- Nicholas Konz, Geffen Cooper, Jie Peng, et al. (2026). Physiological world models need an explicit model of observation. arXiv:2612.31082.
- Nikki L. B. Freeman, Yating Zou, Kyungbok Lee, et al. (2026). The Fidelity and Feedback Traps: The Case for Health Digital Twins as Modular Evolving Causal Systems. arXiv:2607.27192.
- Nina Galanter, Marco Carone, Ronald C. Kessler, Alex R. Luedtke (2024). Can the potential benefit of individualizing treatment be assessed using trial summary statistics alone?. American Journal of Epidemiology. doi:10.1093/aje/kwae040.
- Olav Laudy (2026). The Digital Twin Counterfactual Framework: A Validation Architecture for Simulated Potential Outcomes. arXiv:2604.01325.
- Oliver Kuß, Marie Elisabeth Opitz, Lea Verena Brandstetter, et al. (2023). How amenable is type 2 diabetes treatment for precision diabetology? A meta-regression of glycaemic control data from 174 randomised trials. Diabetologia. doi:10.1007/s00125-023-05951-2.
- Orestis Efthimiou, Jeroen Hoogland, Thomas P. A. Debray, et al. (2023). Measuring the performance of prediction models to personalize treatment choice. Statistics in Medicine. doi:10.1002/sim.9665.
- Paul A. Hilders, Lada Lijović, Merijn C. Reuland, et al. (2026). Digital twin-based simulation of physiological responses to prone positioning in mechanically ventilated ICU patients. Intensive Care Medicine Experimental. doi:10.1186/s40635-026-01004-1.
- Peng Wu, Xiaojie Mao (2026). The promises of multiple experiments: identifying joint distribution of potential outcomes. Journal of the Royal Statistical Society Series B (Statistical Methodology). doi:10.1093/jrsssb/qkag118.
- Peterson Co, Sicheng Hu, Chunxuan Jiao, et al. (2026). WorldSimProbe: Diagnosing Simulator Faithfulness in Action-Conditioned World Models for Embodied Manipulation. arXiv:2608.09298.
- Qin Zhao, Haobo Li, Yanhong Zeng, et al. (2026). Correlation Is Not Agreement: Rethinking World Models as Robot Policy Evaluators. arXiv:2612.26425.
- Raj Chetty, Jamie Fogel, Lawrence F. Katz, et al. (2026). Experimentally Validated Digital Twins: Evaluating Workforce Training Programs in the Age of Big Data. arXiv:2611.03938.
- Randy L. Buckner, Deanna M. Barch, Patrick Mair, et al. (2026). Within-Subject Precision Measurement: Theory and Utility of Assessing Change Scores and Their Variance. bioRxiv (Cold Spring Harbor Laboratory). doi:10.64898/2026.11.16.767165.
- Richard M. Bergenstal, Revital Nimri, Roy W. Beck, et al. (2021). A comparison of two hybrid closed-loop systems in adolescents and young adults with type 1 diabetes (FLAIR): a multicentre, randomised, crossover trial. The Lancet. doi:10.1016/S0140-6736(20)32514-9.
- Riddhi Singhvi (2026). Meal Scoring Rules and Postprandial Glucose Responses Within and Between Participants in CGMacros. Zenodo. doi:10.5281/zenodo.23123306.
- Rob Cornish, Muhammad Faaiz Taufiq, Arnaud Doucet, Chris Holmes (2023). Causal Falsification of Digital Twins. arXiv:2301.07210. [Accepted for publication in the Journal of Machine Learning Research (JMLR)]
- Rohan Tangri, Jan-Peter Calliess (2026). Probably Safe Sim-to-Real Transfer with Lifetime Validity. arXiv:2611.09344.
- Saeed Farzi, Christopher Kipps, John McBeth, et al. (2026). Concordance Plausibility Check for Intervention-Conditioned Human Digital Twins. arXiv:2610.24577.
- Sergey Arkhangelskiy, Dmitry Matov, Vladimir Yakunin, Alexander Sobol (2026). PhAIL: Real-Robot Policy Benchmarking from First Principles. arXiv:2612.16633.
- Shuo Wang, Hanyuan Xu, Yingdong Hu, et al. (2026). A Practical Recipe Towards Improving Sim-and-Real Correlation for VLA Evaluation. arXiv:2606.10366.
- Stephen John Senn (2015). Mastering variation: variance components and personalised medicine. Statistics in Medicine. doi:10.1002/sim.6739.
- Stephen John Senn, Katie Rolfe, Steven A. Julious (2010). Investigating variability in patient response to treatment – a case study from a replicate cross-over study. Statistical Methods in Medical Research. doi:10.1177/0962280210379174.
- Tianzhuo Yang, Zihan Shen, Zirui Mi, et al. (2026). MiraBench: Evaluating Action-Conditioned Reliability in Robotic World Models. arXiv:2605.29360.
- Tijmen Koopsen, Willem Gerrits, Nick van Osta, et al. (2023). Virtual pacing of a patient’s digital twin to predict left ventricular reverse remodelling after cardiac resynchronization therapy. EP Europace. doi:10.1093/europace/euae009.
- Veronica Merlo, Ciarán J. Nolan, Conor B. Branigan, et al. (2026). Inter‐ and intra‐individual variability of the acute glucose response to postprandial exercise in healthy adults: A replicate crossover trial. Experimental Physiology. doi:10.1113/ep093894.
- Victor Li, Owen Tucker, Michael S. Hughes, et al. (2026). Evaluating Type-1 Diabetes Digital Twins by Decision Quality. arXiv:2610.30577.
- Wanshu Fan, Zhongxiu Cong, Zhaoyan Chen, et al. (2026). Medical world models in healthcare: capabilities, evidence, and trustworthy clinical translation. arXiv:2607.25242.
- Wei-Cheng Tseng, Gashon Hussein, Yuzhu Dong, et al. (2026). SC3-Eval: Evaluating Robot Foundation Models via Self-Consistent Video Generation. arXiv:2606.18610.
- WorldMind Team (2026). WorldTruth: Benchmarking Failure Fidelity in Robotic World Models. arXiv:2612.11851.
- Xingrui Gu, Hanxue Gu, Yuxiang Zhang, Yang Yang (2026). Patient, Place, Prior (P$^3$): What Counts as Personalization in Medical World Models?. arXiv:2610.09194.
- Xuanlin Li, Kyle Hsu, Jiayuan Gu, et al. (2025). Evaluating Real-World Robot Manipulation Policies in Simulation. Conference on Robot Learning. doi:10.48550/arxiv.2405.05941.
- Xuanrui Huang (2026). Evaluation Ceilings for Perturbation-Response Models Depend on the Conditions of Repetition. arXiv:2612.35243.
- Yicheng Qi, Xiyi Xiong (2026). Same Predictions, Different Harms: Causal Auditing of Patient World Models. arXiv:2610.05198.
- Yifan Jin, Tao Liu (2026). When to Trust Simulated Patient Responses:Support-Gated World Models for Vasopressor Decision Support. arXiv:2611.18458.
- Yogish C. Kudva, Robert J. Henderson, Lauren G. Kanapka, et al. (2024). Automated Insulin Delivery in Older Adults with Type 1 Diabetes. NEJM Evidence. doi:10.1056/EVIDoa2400200.
- Yongqi Huang, Hanzhi Wang, Chenyu Li, Parker C. Wilson (2026). The recoverable resolution of cellular perturbation-response prediction. bioRxiv (Cold Spring Harbor Laboratory). doi:10.64898/2026.09.30.755756.
- Yue Ma, Yuanqing Fu, Yunyi Tian, et al. (2021). Individual Postprandial Glycemic Responses to Diet in n-of-1 Trials: Westlake N-of-1 Trials for Macronutrient Intake (WE-MACNUTR). Journal of Nutrition. doi:10.1093/jn/nxab227.
- Yujia Chen, Bowen Weng (2026). Betting for Sim-to-Real Performance Certificates. arXiv:2608.21572.
- Yulin Zhao (2026). Measurement Reliability Confounds Cross-Regime Comparisons of Postprandial Glucose Prediction: Evidence from Bidirectional Cross-Cohort Transfer. Research Square. doi:10.21203/rs.3.rs-11558064/v1.
- Yunlong Wang, David Ka-Wai Yung, Jay Nanavati, et al. (2026). When Can Patient Models Support Virtual Control Arms? A World Model and a Clinical Language Model on 72 Oncology Trials. arXiv:2612.22219. [Accepted at the AAAI-27 Workshop on Medical World Models (MedWM)]
- Zaid Mahboob, Yujia Chen, Bowen Weng (2026). Betting for Sim-to-Real Performance Evaluation. arXiv:2604.24018. [Accepted to RSS 2026, with DOI pending]
- Zhehao Zhang, Thomas S. Richardson (2025). Individual Treatment Effect: Prediction Intervals and Sharp Bounds. arXiv:2506.07469.
