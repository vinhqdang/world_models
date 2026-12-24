# Literature review: digital twins và physical AI

Ngày tìm: 2026-12-24. Dạng: narrative/integrative, có ghi lại cách tìm (`PROTOCOL.md`, `search.py`, `search2.py`). Không phải systematic review.

## 1. Cách tìm

| Bước | Số lượng |
|---|---|
| Vòng 1: 43 query trên arXiv, OpenAlex, PubMed | 1.328 kết quả, 1.157 bài sau khi bỏ trùng tiêu đề |
| Lọc vòng 1 | đọc tiêu đề của cả 1.157 bài |
| Lọc vòng 2 | đọc abstract của 83 bài |
| Đọc toàn văn hoặc một phần toàn văn | 12 bài (cột "Mức đọc" bên dưới) |
| Vòng 2: 20 query nhắm vào khoảng trống nghi ngờ | xem `search_log2.csv` |

**Mức đọc:** T = đọc phần lớn toàn văn; P = đọc một số phần hoặc tìm theo từ khoá trong toàn văn; A = chỉ abstract. Với bài mức A, bảng không nêu điểm yếu phương pháp.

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
| Ibrahim et al. 2026 (Front. Endocrinol.) | A | Trên người thật: LSTM có sai số thấp vẫn có thể "mù" với insulin | không đánh giá |
| Vallée 2026; Freeman et al. 2026; Farzi et al. 2026 | A | Cùng kêu gọi kiểm định vượt ra ngoài độ chính xác dự báo | không đánh giá |
| Sel et al. 2025 (npj Digit. Med.) | A | Tổng quan VVUQ cho twin y tế | không đánh giá |

### 2.2 Hiệu ứng cá nhân: giới hạn lý thuyết và dữ liệu lặp

| Bài | Mức đọc | Nói gì |
|---|---|---|
| Tao et al. 2026 (2605.05051) | P | Không thể có prediction set distribution-free, không tầm thường cho hiệu ứng cá nhân |
| Zhang & Richardson 2025 (2506.07469) | A | Chặn sharp cho phân phối hiệu ứng cá nhân |
| Bodik et al. 2025 (2507.12581) | A | Đưa tương quan giữa hai outcome tiềm năng vào làm tham số để khoảng dự đoán hẹp lại |
| Wu & Mao 2026 (JRSS-B) | A | Dùng nhiều thử nghiệm để nhận dạng phân phối chung, với giả định transportability |
| Sundström et al. 2023 (JAMA) | A | Crossover lặp với 4 thuốc huyết áp, đo mức lợi có thể có khi chọn thuốc theo cá nhân |
| Ma et al. 2021, WE-MACNUTR | A | N-of-1 với hai chế độ ăn, 3 chu kỳ, 30 người, có CGM |
| Merlo et al. 2026 | A | Crossover lặp, 12 người: không phát hiện khác biệt nhất quán giữa người với người về phản ứng glucose |
| Giosuè et al. 2026 | A | 102 người T2D ăn cùng bữa sáng 2 lần; ICC của đỉnh glucose 0,69 |
| Daanje et al. 2023, RepEAT | A | Thiết kế 3 chu kỳ x 3 tuần, 53 người hoàn thành |
| Huang et al. 2026 (tế bào) | A | Ý tương tự ở virtual cell: mô hình giữ hiệu ứng chung nhưng làm mất phần riêng theo bối cảnh |

### 2.3 Robot và physical AI

| Bài | Mức đọc | Nói gì |
|---|---|---|
| Zhao et al. 2026, Correlation Is Not Agreement (2612.26425) | P | World model xếp hạng policy đúng hoàn toàn nhưng sai 46% phán quyết từng lần chạy. Closed-loop khớp 48-52%, trong khi hai lần chạy thật lặp lại chỉ khớp nhau 71,4% (khoảng 95%: 55,6-86,5) |
| GigaWorld 2026; PolaRiS 2025; SIMPLER (Li et al.); Kadian et al. 2019 | A | Chấm simulator hoặc world model bằng tương quan với robot thật |
| Badithela et al. 2025; Mahboob et al. 2026; Chen & Weng 2026; Tangri & Calliess 2026 | A; Chen & Weng: P | Certificate từ sim sang thật bằng prediction-powered inference hoặc betting |
| Mittal & Gupta 2026 (2610.35877) | P | Đổi policy làm hỏng coverage của conformal; sửa bằng trọng số |
| Chen et al. 2026, TwinWM (2612.08422) | A | Lấy twin làm "đáp án" cho hành động counterfactual chưa từng chạy trên robot thật |
| Zhang et al. 2026 (2608.11601) | A | World model lái xe: dự đoán theo hành động khác với counterfactual thật sự |

## 3. Tổng hợp

**Điểm đồng thuận.** Ở cả y tế lẫn robot, nhiều nhóm độc lập cùng kết luận: dự báo giỏi hoặc tương quan cao chưa đủ để tin câu trả lời "nếu làm khác đi" (2610.30577, 2611.22537, 2612.26425, Ibrahim et al.). Chỉ nói lại điều này thì không còn mới.

**Các mâu thuẫn đáng chú ý**
1. *Twin có cần cá nhân hoá không?* RCT của Kovatchev et al. (72 người) báo time-in-range tăng từ 72% lên 77% khi dùng twin. Nhưng ở 2610.30577, mô hình bệnh nhân trung bình xếp hạng điều trị gần ngang twin cá nhân. Hai kết quả không trái nhau: một bên đo cả quy trình can thiệp, một bên chỉ đo việc xếp hạng trên người ảo. Chưa bên nào đo riêng phần cá nhân.
2. *Phản ứng glucose có ổn định theo người không?* Mức glucose tuyệt đối khá ổn định (Giosuè et al.), còn *hiệu ứng* của can thiệp thì không thấy nhất quán (Merlo et al., n nhỏ). Đây là hai đại lượng khác nhau và dễ bị lẫn.
3. *Robot:* các bài báo tương quan cao với robot thật, còn 2612.26425 cho thấy tương quan che mất sai số từng lần chạy.

## 4. Các khoảng trống

| | Khoảng trống | Mức cạnh tranh | Nhận định |
|---|---|---|---|
| G1 | **Trần lặp lại cho phần cá nhân của hiệu ứng.** Twin tự nhận dự đoán được "người này phản ứng khác người kia thế nào". Phần đó tối đa dự đoán được bao nhiêu, và twin hiện nay đạt bao nhiêu phần của trần, đo trên người thật và robot thật có lặp? | Trung bình | **Ưu tiên** |
| G2 | Nhận dạng và chặn counterfactual cho twin | Rất đông: DTCF, 2610.31706, 2607.21667, WorldKernel, 2605.05051 | Tránh, lại gần bài S&C |
| G3 | Certificate từ sim sang thật cho robot | Đông: ít nhất 4 bài ở trên | Tránh |
| G4 | Benchmark mới cho world model robot | Rất đông, cần robot thật | Tránh |

**Vì sao G1 còn chỗ.** Từng mảnh đã có: phân tích phương sai trong crossover lặp (y học), trần lặp lại cho một thí nghiệm robot (2612.26425), so với trung bình quần thể (P3). Trong các bài đã đọc, tao chưa thấy bài nào (a) định nghĩa trần cho *hiệu ứng cá nhân*, (b) có suy luận thống kê cho tỉ số "twin đạt / trần", (c) chấm twin thật trên người thật ăn hoặc dùng nhiều can thiệp có lặp. Đây là kết luận từ phạm vi tìm này, chưa phải bằng chứng rằng không ai làm.

## 5. Thử tính khả thi trên CGMacros

`pilot/`, dữ liệu tải từ PhysioNet, SHA256 khớp.
- 6 loại bữa sáng chuẩn, 45 người, 426 bữa. 173 ô người x bữa có đủ 2 lần; 44 người có ít nhất 2 loại bữa được lặp.
- Với 4 bữa chính, iAUC 2 giờ, cảm biến Libre, n = 41. Độ lệch chuẩn: giữa người 51,3; người x bữa 13,4; giữa hai lần lặp 27,3 (mg/dL x giờ).
- Phần ổn định của hiệu ứng cá nhân, trong một lần đo: **0,19 (khoảng bootstrap 95%: -0,10 đến 0,40)**. Dexcom cũng cho 0,19 (-0,08 đến 0,39).

Đọc là: người khác nhau rất nhiều về *mức* glucose, nhưng khác biệt ổn định về *hiệu ứng* của bữa ăn thì nhỏ và chưa tách được khỏi 0. Nếu đúng, một twin có thể trông rất "cá nhân" chỉ nhờ đoán đúng mức nền.

**Hạn chế của pilot:** thứ tự bữa gần như giống nhau ở mọi người, tức không ngẫu nhiên hoá, nên loại bữa lẫn với ngày; mỗi ô chỉ có 2 lần; nhiều tổ hợp chỉ số đã được tính (12 dòng), không hiệu chỉnh; chưa chạy twin nào.

## 6. Kill test đề xuất cho G1

1. **Độ mới:** tìm sâu về "noise ceiling", "reliability", "treatment-by-patient interaction" trong y thống kê và pharmacometrics. Chết nếu đã có bài đưa ra trần cho hiệu ứng cá nhân và dùng nó chấm twin.
2. **Độ mạnh:** mô phỏng xem với n khoảng 40, 2 lần lặp thì khoảng tin cậy của tỉ số "twin / trần" có dùng được không. Chết nếu luôn chứa cả 0 lẫn 1 và không gộp thêm được dữ liệu.
3. **Dữ liệu thứ hai:** cần ít nhất một bộ crossover lặp có ngẫu nhiên hoá và tải được. Chưa xác nhận bộ nào (WE-MACNUTR, RepEAT, thử nghiệm huyết áp đều chưa kiểm tra quyền truy cập).
4. **Robot:** cần dữ liệu chạy thật lặp lại từ cùng trạng thái đầu. Chưa kiểm tra 2612.26425 có công bố dữ liệu không.

## 7. Ảnh hưởng tới bài S&C đã nộp

WorldKernel (2606.10934, tháng 6/2026) chưa được cite trong bài S&C. Trùng ý dùng tính PSD của moment bậc hai giữa các can thiệp để chặn counterfactual. Khác: họ xét outcome nhị phân với marginal đã biết; trong phần đã đọc không có hiệp biến, ước lượng từ mẫu hữu hạn hay certificate đối ngẫu. Nên thêm vào Related work khi có vòng revise.

## 8. Hạn chế của review này

- Lệch về thời gian và loại nguồn: 504/1.157 bài là năm 2026, và đa số bài chính là preprint chưa bình duyệt.
- OpenAlex và phần lớn query arXiv chỉ lấy tối đa 40 kết quả đầu mỗi query. Semantic Scholar không truy cập được (HTTP 429). Chưa lần theo trích dẫn hai chiều.
- Một lượt lọc, không có người thứ hai kiểm tra độc lập.

## 9. Tài liệu tham khảo

Metadata lấy từ arXiv API và OpenAlex, không gõ tay.

- Aaron Hengist, Jude Anthony Ong, Katherine McNeel, et al. (2024). Imprecision nutrition? Intraindividual variability of glucose responses to duplicate presented meals in adults without diabetes. American Journal of Clinical Nutrition. doi:10.1016/j.ajcnut.2024.10.007.
- Aaron R. Caldwell, David B. Allison, Andrew William Brown, et al. (2025). Concerns regarding the standard deviation of individual responses for assessing treatment response heterogeneity. Journal of Applied Physiology. doi:10.1152/japplphysiol.00485.2025.
- Abhishek Kadian, Joanne Truong, Aaron Gokaslan, et al. (2019). Sim2Real Predictivity: Does Evaluation in Simulation Predict Real-World Performance?. arXiv:1912.06321.
- Ahmed Ibrahim, Ameen Banjar, Simon Harper, et al. (2026). Forecasting accuracy is not enough: safety-oriented evaluation of neural digital twins prior to in-silico insulin and carbohydrate intervention in type 1 diabetes. Frontiers in Endocrinology. doi:10.3389/fendo.2026.1958918.
- Aishwarya Mandyam, Jason Meng, Ge Gao, et al. (2025). PERRY: Policy Evaluation with Confidence Intervals using Auxiliary Data. arXiv:2507.20068.
- Alexandre Vallée (2026). Validating medical digital twins for clinical decision support: beyond predictive accuracy. JAMIA Open. doi:10.1093/jamiaopen/ooag160.
- Annalisa Giosuè, Roberta Testa, Giovanna D’Abbronzo, et al. (2026). Reproducibility of continuous glucose monitoring-derived postprandial glucose features and their association with glycemic control in type 2 diabetes. Nutrition and Diabetes. doi:10.1038/s41387-026-00435-9.
- Apurva Badithela, David Snyder, Lihan Zha, et al. (2025). Reliable and Scalable Robot Policy Evaluation with Imperfect Simulators. arXiv:2510.04354.
- Arhan Jain, Mingtong Zhang, Kanav Arora, et al. (2025). PolaRiS: Scalable Real-to-Sim Evaluations for Generalist Robot Policies. arXiv:2512.16881.
- Ayush Gaggar, Jared Berry, Todd D. Murphey (2026). Does Your World Model Know Actions Have Consequences?. arXiv:2611.15048.
- Ayush Mittal, Dhruv Gupta (2026). Calibrated for Which Policy? Conformal Uncertainty for Fixed World Models Under Intervention. arXiv:2610.35877.
- Boris P. Kovatchev, Patricio H. Colmegna, Jacopo Pavan, et al. (2025). Human-machine co-adaptation to automated insulin delivery: a randomised clinical trial using digital twin technology. npj Digital Medicine. doi:10.1038/s41746-025-01679-y.
- Chen Chen, Chaonan Ji, Hanzhuo Huang, et al. (2026). A Twin Knows What Pixels Don't: Video Generators as Physically Grounded Robot World Models. arXiv:2612.08422.
- Chongguang Tao, Zheng Zhou, Yuhong Yang (2026). Impossibility of Distribution-Free Predictive Inference for Individual Treatment Effects. arXiv:2605.05051.
- Cong Cao (2026). Where the Data End and the Mechanism Begins: Doubly Robust Causal Digital Twins for Treatment Strategies. arXiv:2610.31706.
- Fabio Rovai (2026). WorldKernel: A World Model is the Coupling Kernel of Admissible Possible Worlds. arXiv:2606.10934.
- Faraz Dadgostari, Neda Nazemi (2026). Equilibrium Causal Digital Twins: Validation, Transport, and Identification Limits. arXiv:2607.21667.
- Garud Iyengar, Yu-Shiou Willy Lin, Kaizheng Wang (2025). Model-Free Assessment of Simulator Fidelity via Quantile Curves. arXiv:2512.05024. [Accepted to NeurIPS 2026]
- Giacomo Cappon, Martina Vettoretti, Giovanni Sparacino, et al. (2023). ReplayBG: A Digital Twin-Based Methodology to Identify a Personalized Model From Type 1 Diabetes Data and Simulate Glucose Concentrations to Assess Alternative Therapies. IEEE Transactions on Biomedical Engineering. doi:10.1109/TBME.2023.3286856.
- GigaWorld Team, Angyuan Ma, Boyuan Wang, et al. (2026). GigaWorld-1: A Roadmap to Build World Models for Robot Policy Evaluation. arXiv:2607.02642.
- Jiaru Zhang, Can Cui, Yi Xu, et al. (2026). How Can Driving World Models Do Counterfactual Prediction?. arXiv:2608.11601.
- Johan Sundström, Lars Lind, Shamim Nowrouzi, et al. (2023). Heterogeneity in Blood Pressure Response to 4 Antihypertensive Drugs: A Randomized Clinical Trial. JAMA. doi:10.1001/jama.2023.3322.
- Juraj Bodik, Yaxuan Huang, Bin Yu (2025). Cross-World Assumption and Refining Prediction Intervals for Individual Treatment Effects. arXiv:2507.12581.
- Kaan Sel, Andrea J. Hawkins-Daarud, Anirban Chaudhuri, et al. (2025). Survey and perspective on verification, validation, and uncertainty quantification of digital twins for precision medicine. npj Digital Medicine. doi:10.1038/s41746-025-01447-y.
- Karthik Iyer (2026). Testing World Models on Actions They Have Never Seen: Evidence from Stores, a Clinic and Carts. arXiv:2611.22537.
- Ke Liu, Mengxuan Li, Yanyi Bao, et al. (2026). Medical world models: representing medical states, modelling clinical dynamics and guiding intervention policies. arXiv:2606.16721.
- Monique Daanje, Els Siebelink, Frank Vrieling, et al. (2023). Are postprandial glucose responses sufficiently person-specific to use in personalized dietary advice? Design of the RepEAT study: a fully controlled dietary intervention to determine the variation in glucose responses. Frontiers in Nutrition. doi:10.3389/fnut.2023.1281978.
- Nikki L. B. Freeman, Yating Zou, Kyungbok Lee, et al. (2026). The Fidelity and Feedback Traps: The Case for Health Digital Twins as Modular Evolving Causal Systems. arXiv:2607.27192.
- Olav Laudy (2026). The Digital Twin Counterfactual Framework: A Validation Architecture for Simulated Potential Outcomes. arXiv:2604.01325.
- Peng Wu, Xiaojie Mao (2026). The promises of multiple experiments: identifying joint distribution of potential outcomes. Journal of the Royal Statistical Society Series B (Statistical Methodology). doi:10.1093/jrsssb/qkag118.
- Qin Zhao, Haobo Li, Yanhong Zeng, et al. (2026). Correlation Is Not Agreement: Rethinking World Models as Robot Policy Evaluators. arXiv:2612.26425.
- Riddhi Singhvi (2026). Meal Scoring Rules and Postprandial Glucose Responses Within and Between Participants in CGMacros. Zenodo. doi:10.5281/zenodo.23123306.
- Rob Cornish, Muhammad Faaiz Taufiq, Arnaud Doucet, Chris Holmes (2023). Causal Falsification of Digital Twins. arXiv:2301.07210. [Accepted for publication in the Journal of Machine Learning Research (JMLR)]
- Rohan Tangri, Jan-Peter Calliess (2026). Probably Safe Sim-to-Real Transfer with Lifetime Validity. arXiv:2611.09344.
- Saeed Farzi, Christopher Kipps, John McBeth, et al. (2026). Concordance Plausibility Check for Intervention-Conditioned Human Digital Twins. arXiv:2610.24577.
- Veronica Merlo, Ciarán J. Nolan, Conor B. Branigan, et al. (2026). Inter‐ and intra‐individual variability of the acute glucose response to postprandial exercise in healthy adults: A replicate crossover trial. Experimental Physiology. doi:10.1113/ep093894.
- Victor Li, Owen Tucker, Michael S. Hughes, et al. (2026). Evaluating Type-1 Diabetes Digital Twins by Decision Quality. arXiv:2610.30577.
- Wanshu Fan, Zhongxiu Cong, Zhaoyan Chen, et al. (2026). Medical world models in healthcare: capabilities, evidence, and trustworthy clinical translation. arXiv:2607.25242.
- WorldMind Team (2026). WorldTruth: Benchmarking Failure Fidelity in Robotic World Models. arXiv:2612.11851.
- Xingrui Gu, Hanxue Gu, Yuxiang Zhang, Yang Yang (2026). Patient, Place, Prior (P$^3$): What Counts as Personalization in Medical World Models?. arXiv:2610.09194.
- Xuanlin Li, Kyle Hsu, Jiayuan Gu, et al. (2025). Evaluating Real-World Robot Manipulation Policies in Simulation. Conference on Robot Learning. doi:10.48550/arxiv.2405.05941.
- Yifan Jin, Tao Liu (2026). When to Trust Simulated Patient Responses:Support-Gated World Models for Vasopressor Decision Support. arXiv:2611.18458.
- Yongqi Huang, Hanzhi Wang, Chenyu Li, Parker C. Wilson (2026). The recoverable resolution of cellular perturbation-response prediction. bioRxiv (Cold Spring Harbor Laboratory). doi:10.64898/2026.09.30.755756.
- Yue Ma, Yuanqing Fu, Yunyi Tian, et al. (2021). Individual Postprandial Glycemic Responses to Diet in n-of-1 Trials: Westlake N-of-1 Trials for Macronutrient Intake (WE-MACNUTR). Journal of Nutrition. doi:10.1093/jn/nxab227.
- Yujia Chen, Bowen Weng (2026). Betting for Sim-to-Real Performance Certificates. arXiv:2608.21572.
- Yunlong Wang, David Ka-Wai Yung, Jay Nanavati, et al. (2026). When Can Patient Models Support Virtual Control Arms? A World Model and a Clinical Language Model on 72 Oncology Trials. arXiv:2612.22219. [Accepted at the AAAI-27 Workshop on Medical World Models (MedWM)]
- Zaid Mahboob, Yujia Chen, Bowen Weng (2026). Betting for Sim-to-Real Performance Evaluation. arXiv:2604.24018. [Accepted to RSS 2026, with DOI pending]
- Zhehao Zhang, Thomas S. Richardson (2025). Individual Treatment Effect: Prediction Intervals and Sharp Bounds. arXiv:2506.07469.
