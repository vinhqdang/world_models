# Kết quả mô phỏng độ mạnh cho G1

Thiết kế và ngưỡng chốt trước khi chạy: `DESIGN.md`. Chạy lại: `python simulate.py` (khoảng 1,5 phút, 235 ô, 1.000 bộ dữ liệu mỗi ô; số liệu ở `results.csv`).

**rho** là phần ổn định của hiệu ứng cá nhân trong một lần đo. Pilot CGMacros cho 0,19, khoảng 95% từ -0,10 đến 0,40.

## Kết luận theo ngưỡng đã chốt

**G1 không chết vì độ mạnh.** Bảng dưới là twin tốt (tương quan 0,8 với hiệu ứng cá nhân thật) và đúng thang đo:

| Kiểu nghiên cứu | Thấy tín hiệu, rho 0,19 | Thắng bệnh nhân trung bình, rho 0,19 | Đạt 0,80 ở cả hai test? | rho nhỏ nhất trên lưới để đạt |
|---|---|---|---|---|
| CGMacros (41 người, 4 bữa, lặp 2) | 1,00 | 0,85 | Đạt | 0,19 |
| Crossover lặp, 110 người | 1,00 | 0,82 | Đạt | 0,19 |
| AIDE (80 người, 3 điều trị, không lặp) | 1,00 | 0,73 | Không | 0,3 |
| FLAIR (113 người, 2 điều trị, không lặp) | 0,99 | 0,62 | Không | 0,5 (ở 0,3 là 0,796, sát ngưỡng) |
| Crossover lặp, 40 người | 0,91 | 0,47 | Không | 0,5 (0,806, sát ngưỡng) |

Sai số Monte Carlo khoảng 0,012-0,016.

## Bốn điều rút ra

1. **So với bệnh nhân trung bình không cần đo lặp.** Đo lặp chỉ cần để ước lượng trần. Vì vậy AIDE và FLAIR dùng được cho câu hỏi "có hơn trung bình không", nếu rho của đợt 12 tuần đủ lớn. Hiện chưa biết rho đó.
2. **Rò rỉ dữ liệu là nguy cơ lớn nhất.** Nếu twin được hiệu chỉnh trên chính lần đo dùng để chấm, một twin không có kỹ năng gì vẫn bị báo là có tín hiệu trong 52-100% trường hợp, và bị báo là thắng trung bình tới 99% (kiểu FLAIR, rho 0,19). Xáo twin giữa các người không phát hiện được lỗi này. Twin phải được hiệu chỉnh trên giai đoạn riêng.
3. **Tương quan tốt chưa đủ.** Twin tương quan 0,8 nhưng phóng đại hiệu ứng 2,5 lần thì gần như không bao giờ thắng trung bình (tối đa 0,02), dù tín hiệu vẫn thấy rõ.
4. **Tương quan với hiệu ứng thật chỉ ước lượng được thô.** Đạt tiêu chí đã chốt ở cả ba kiểu có lặp (độ phủ 0,93), nhưng khoảng tin cậy rộng 0,44-0,60 khi rho = 0,19, nên khó phân biệt twin 0,5 với twin 0,8. `DESIGN.md` gọi đại lượng này là "fraction captured"; tên đó gây hiểu nhầm, vì nó là tương quan và bỏ qua thang đo. Tương quan 0,8 ứng với 64% phương sai.

## Kiểm tra

- **Ngưỡng báo động giả 0,07 bị vượt ở 2 ô** không có rò rỉ: AIDE rho 0,5 (0,071) và crossover 40 người, đuôi dày, rho 0,19 (0,079). Chạy lại 10.000 bộ dữ liệu mỗi ô với seed khác cho 0,049 và 0,048, nên đây là dao động ngẫu nhiên.
- Test "thắng trung bình" ở q = 0 quá dễ đạt, vì twin nhiễu luôn thua. Kiểm tra bổ sung sau khi chạy, đúng tại ranh giới hoà (phóng đại 2 lần): báo động giả 0,051 cho CGMacros và FLAIR.
- Bốn ô được viết lại độc lập bằng vòng lặp đơn giản, khớp trong phạm vi sai số Monte Carlo.

## Giới hạn

Đây là số **lạc quan**: hiệu ứng cá nhân hoàn toàn ổn định qua các lần lặp, phương sai bằng nhau giữa các điều trị, không có ảnh hưởng của đợt hay dư âm điều trị, không thiếu dữ liệu, và rho coi như đã biết. CGMacros thật không ngẫu nhiên hoá thứ tự bữa, nên đạt độ mạnh không có nghĩa là kết luận nhân quả được.
