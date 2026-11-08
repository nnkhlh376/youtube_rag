# Duyệt bộ eval

Bấm từng link để mở video đúng đoạn đáp án (gold), kiểm tra câu hỏi, đoạn video và đáp án mẫu có khớp nhau không. Câu sai thì sửa trong `questions.jsonl` (hoặc ghi chú ở đây) rồi chạy lại `uv run python -m eval.make_review`.

★ = nên duyệt trước (17 câu: smoke set, so sánh, tổng hợp). Đoạn gold là cả chunk (~1–3 phút), nên câu trả lời nằm *đâu đó* trong đoạn.

## Trong một video (20)

### q01 · en
**In the course's notation, what does the superscript i in x^(i) mean — is it an exponent?**

- [#9 Machine Learning Specialization [Course 1, Week 1, Lesson 3] @ 06:10–10:27](https://www.youtube.com/watch?v=dLc-lfEEYss&t=370s)

> No. The superscript (i) in parentheses is an index: x^(i), y^(i) is the i-th training example, i.e. row i of the training set table. It is not exponentiation.

- [ ] Đã duyệt

### q02 · en
**Why does the squared error cost function divide by 2m rather than just summing the squared errors?**

- [#11 Machine Learning Specialization [Course 1, Week 1, Lesson 3] @ 05:31–08:32](https://www.youtube.com/watch?v=CFN5zHzEuGY&t=331s)

> Dividing by m averages the squared error, so the cost doesn't automatically grow as the training set gets larger. The extra division by 2 is a convention that makes later calculations (the derivatives) neater; the cost works either way.

- [ ] Đã duyệt

### q03 · en
**Why can gradient descent started from two nearby points end up in different minima?**

- [#15 Machine Learning Specialization [Course 1, Week 1, Lesson 4] @ 03:04–08:04](https://www.youtube.com/watch?v=WtlvKq_zxPI&t=184s)

> On a non-bowl-shaped cost surface there can be several valleys. Gradient descent only steps downhill from where it starts, so a start a few steps to the right can lead into a different valley; each bottom is a local minimum and descent won't cross into the other.

- [ ] Đã duyệt

### q04 · en
**If the derivative of the cost at the current w is negative, does a gradient descent step increase or decrease w?**

- [#17 Machine Learning Specialization [Course 1, Week 1, Lesson 4] @ 03:01–06:26](https://www.youtube.com/watch?v=PKm61nrqpCA&t=181s)

> It increases w: the update is w minus alpha times a negative number, which adds a positive amount, moving w to the right and lowering the cost toward the minimum.

- [ ] Đã duyệt

### ★ q05 · en · smoke
**Why can gradient descent still reach a local minimum when the learning rate is kept fixed?**

- [#18 Machine Learning Specialization [Course 1, Week 1, Lesson 4] @ 06:29–09:05](https://www.youtube.com/watch?v=k0h8emRAAHE&t=389s)

> Because the derivative gets smaller as you approach a local minimum, the update steps automatically become smaller too, even with a fixed alpha; at the minimum the derivative is zero and the parameters stop changing.

- [ ] Đã duyệt

### q06 · en
**Can gradient descent on linear regression's squared error cost get stuck in a bad local minimum?**

- [#19 Machine Learning Specialization [Course 1, Week 1, Lesson 4] @ 03:24–06:37](https://www.youtube.com/watch?v=RGL_XUjPkGo&t=204s)

> No. With the squared error cost, linear regression's cost function is convex (bowl-shaped) and has a single global minimum, so with an appropriate learning rate gradient descent always converges to that global minimum.

- [ ] Đã duyệt

### q07 · en
**What does it mean for a model to have high variance, and why is a fourth-order polynomial fit to five houses an example?**

- [#37 Machine Learning Specialization [Course 1, Week 3, Lesson 4] @ 03:07–08:57](https://www.youtube.com/watch?v=8upNQi-40Q8&t=187s)

> High variance means overfitting: the model fits the training set (almost) too well, passing through all five points with zero cost but wiggling so it won't generalize. Slightly different training data would give a totally different function and predictions.

- [ ] Đã duyệt

### q08 · en
**What is the disadvantage of addressing overfitting with feature selection?**

- [#38 Machine Learning Specialization [Course 1, Week 3, Lesson 4] @ 02:40–05:43](https://www.youtube.com/watch?v=1kgcON0Eauc&t=160s)

> Using only a subset of features throws away some of the information you have about the examples, even though all the features might be useful for the prediction.

- [ ] Đã duyệt

### q09 · en
**What happens if the regularization parameter lambda is set extremely large, such as 10^10?**

- [#39 Machine Learning Specialization [Course 1, Week 3, Lesson 4] @ 05:44–09:04](https://www.youtube.com/watch?v=NIiZZY7nlfU&t=344s)

> The regularization term dominates, so all w_j are pushed to nearly zero; f(x) becomes roughly b, a horizontal line, and the model underfits. (Lambda = 0 overfits instead.)

- [ ] Đã duyệt

### q10 · en
**Why can regularized gradient descent be seen as shrinking each w_j a little on every iteration?**

- [#40 Machine Learning Specialization [Course 1, Week 3, Lesson 4] @ 03:03–06:30](https://www.youtube.com/watch?v=jhrrw8Iuus0&t=183s)

> Rearranging the update gives w_j := w_j(1 - alpha*lambda/m) - (usual update). With e.g. alpha=0.01, lambda=1, m=50 the factor is 0.9998, so every iteration multiplies w_j by a number slightly below one before the normal gradient step.

- [ ] Đã duyệt

### q11 · vi
**Định lý No Free Lunch nói gì và nó gợi ý điều gì khi giải một bài toán học máy mới?**

- [Tự học Machine Learning | 1.3. Overfitting và Khả năng tổng quát hoá | Thân Quang Khoát @ 05:43–08:05](https://www.youtube.com/watch?v=mzBR0hbN2Uk&t=343s)

> Không có thuật toán nào luôn hiệu quả nhất trên mọi miền ứng dụng; miền khác nhau có thể có thuật toán tốt nhất khác nhau. Vì vậy với mỗi bài toán mới cần tìm và lựa chọn thuật toán phù hợp nhất, không mặc định dùng lại thuật toán đã tốt ở bài toán khác.

- [ ] Đã duyệt

### q12 · vi
**Vì sao không thể cực tiểu hóa trực tiếp lỗi kỳ vọng mà phải dùng lỗi thực nghiệm (RSS) để huấn luyện mô hình tuyến tính?**

- [Tự học Machine Learning | 3.1. Hồi quy tuyến tính | Thân Quang Khoát @ 15:39–18:43](https://www.youtube.com/watch?v=3dC-_GAs2zI&t=939s)

> Lỗi kỳ vọng tính trên toàn bộ không gian dữ liệu, nhưng thực tế ta chỉ có một tập huấn luyện hữu hạn nên không tính được. Vì vậy dùng lỗi thực nghiệm RSS = tổng bình phương (y_i - f(x_i)) trên tập D; chia cho m thì nó là một xấp xỉ của lỗi kỳ vọng.

- [ ] Đã duyệt

### q13 · vi
**Phương pháp bình phương tối thiểu (OLS) có những nhược điểm gì?**

- [Tự học Machine Learning | 3.2. Bình phương tối thiểu | Thân Quang Khoát @ 07:39–13:02](https://www.youtube.com/watch?v=fEYG6n26KjU&t=459s)

> Ma trận AᵀA có thể không khả nghịch (nhiều thuộc tính, các cột phụ thuộc); tính nghịch đảo rất tốn kém khi số chiều lớn (ảnh, văn bản tf-idf hàng triệu chiều); và OLS chỉ cực tiểu lỗi trên tập huấn luyện, không quan tâm dữ liệu tương lai nên dễ bị overfitting.

- [ ] Đã duyệt

### q14 · vi
**Công thức nghiệm của hồi quy Ridge giúp tránh nhược điểm nào của phương pháp OLS?**

- [Tự học Machine Learning | 3.3. Hồi quy Ridge | Thân Quang Khoát @ 10:37–12:04](https://www.youtube.com/watch?v=-ya_CVVr59w&t=637s)

> Nghiệm Ridge là w = (AᵀA + λI)⁻¹Aᵀy; với λ > 0 ma trận AᵀA + λI luôn khả nghịch, nên luôn tính được nghiệm, tránh trường hợp AᵀA suy biến của OLS.

- [ ] Đã duyệt

### ★ q15 · vi · smoke
**Vì sao hồi quy LASSO được xem là có khả năng lựa chọn thuộc tính?**

- [Tự học Machine Learning | 3.4. Hồi quy LASSO | Thân Quang Khoát @ 08:06–10:49](https://www.youtube.com/watch?v=6WpU1hsCknk&t=486s)

> Ràng buộc chuẩn L1 tạo miền hình thoi (đa diện) nên nghiệm hay rơi vào đỉnh nằm trên trục tọa độ, tức là nghiệm thưa với nhiều trọng số bằng 0. Hàm f khi đó chỉ dùng các thuộc tính có trọng số khác 0, nên LASSO vừa thu hẹp miền tìm kiếm vừa chọn thuộc tính.

- [ ] Đã duyệt

### q16 · vi
**Khi nào nên dùng MAE thay vì MSE làm hàm mất mát cho bài toán hồi quy?**

- [Hàm Mất Mát (Loss Function) là gì? MSE, MAE, BCE @ 04:47–07:35](https://www.youtube.com/watch?v=YHqFRk38iGs&t=287s)

> MSE bình phương sai số nên phạt rất nặng sai số lớn và nhạy với ngoại lệ; MAE lấy trị tuyệt đối nên mọi đơn vị sai số có trọng lượng như nhau. Dữ liệu nhiều nhiễu, ngoại lệ thì dùng MAE; khi không được phép có sai số lớn (vd liều thuốc) thì dùng MSE.

- [ ] Đã duyệt

### q17 · vi
**Trong ví dụ code dự đoán giá nhà của video Gradient Descent là gì, sau khi huấn luyện thì loss và trọng số w, b thay đổi ra sao?**

- [Gradient Descent là gì? | Tự học AI từ con số 0 @ 08:04–09:28](https://www.youtube.com/watch?v=f3h5CU1808g&t=484s)

> Loss giảm từ khoảng 167.000 xuống còn khoảng 125, và trọng số tiến dần về w ≈ 5,09 và b ≈ 0,06. Nếu chọn alpha quá lớn thì loss không giảm mà tăng vọt.

- [ ] Đã duyệt

### q18 · vi
**Khi dữ liệu có hai đặc trưng (ví dụ diện tích và số phòng), mô hình hồi quy tuyến tính cần tìm một đường thẳng hay gì khác?**

- [Giải Thích Toán Học Trong Hồi Quy Tuyến Tính | Tự học Machine Learning @ 04:33–07:00](https://www.youtube.com/watch?v=av8UxLsJ0KQ&t=273s)

> Không còn là đường thẳng: với 2 biến mô hình y = w0 + w1x1 + w2x2 là một mặt phẳng trong không gian 3D; với nhiều biến hơn là một siêu phẳng. Hàm mất mát MSE và cách cập nhật bằng gradient descent vẫn như cũ, chỉ thêm đạo hàm riêng cho mỗi tham số.

- [ ] Đã duyệt

### q19 · vi
**Trong hồi quy logistic, vì sao cần hàm sigmoid và ngưỡng 0.5 dùng để làm gì?**

- [🧠 Hồi quy logistic là gì? Machine Learning cơ bản @ 03:16–05:20](https://www.youtube.com/watch?v=ZG9ageA0gxg&t=196s)

> Tổ hợp tuyến tính z = w·x + b là số thực bất kỳ nên không dùng làm xác suất được; hàm sigmoid đưa nó về khoảng (0, 1). Sau đó so với ngưỡng (mặc định 0.5, có thể đổi): lớn hơn ngưỡng thì dự đoán 1, nhỏ hơn thì dự đoán 0.

- [ ] Đã duyệt

### q20 · vi
**Khi nào nên dùng Lasso thay vì Ridge, và ElasticNet là gì?**

- [Biểu đồ Loss vs Degree & Regularization trong Polynomial Regression @ 06:34–10:15](https://www.youtube.com/watch?v=h2J6KvKxNF4&t=394s)

> Lasso (L1) có thể ép hệ số về đúng 0 nên loại bỏ đặc trưng; nên dùng khi có nhiều đặc trưng nhưng nghi ngờ chỉ ít cái quan trọng. Ridge (L2) cho mô hình ổn định hơn. ElasticNet kết hợp cả hai khi không chắc nên chọn cái nào.

- [ ] Đã duyệt

## Tìm video (7)

### q21 · vi
**Video nào giải thích hàm mất mát cross-entropy cho bài toán phân loại nhiều lớp?**

- [Hàm Mất Mát (Loss Function) là gì? MSE, MAE, BCE @ 10:37–13:37](https://www.youtube.com/watch?v=YHqFRk38iGs&t=637s)

> Video "Hàm Mất Mát (Loss Function) là gì? MSE, MAE, BCE" của Gà AI: cross-entropy mở rộng BCE cho nhiều lớp, đi cùng softmax và nhãn one-hot, loss rút gọn thành -log xác suất của lớp đúng.

- [ ] Đã duyệt

### q22 · en
**Which videos explain gradient descent or the loss surface with a mountain or hill-walking analogy?**

- [#15 Machine Learning Specialization [Course 1, Week 1, Lesson 4] @ 03:04–06:05](https://www.youtube.com/watch?v=WtlvKq_zxPI&t=184s)
- [Hàm Mất Mát (Loss Function) là gì? MSE, MAE, BCE @ 02:57–04:50](https://www.youtube.com/watch?v=YHqFRk38iGs&t=177s)

> Andrew Ng's gradient descent overview (#15) imagines standing on a hilly park and taking baby steps in the direction of steepest descent; the Gà AI loss-function video imagines a blindfolded person on a foggy mountain feeling the slope to walk down.

- [ ] Đã duyệt

### q23 · vi
**Bài giảng nào so sánh kết quả của OLS, Ridge và LASSO trên bộ dữ liệu bệnh ung thư?**

- [Tự học Machine Learning | 3.3. Hồi quy Ridge | Thân Quang Khoát @ 14:27–17:38](https://www.youtube.com/watch?v=-ya_CVVr59w&t=867s)
- [Tự học Machine Learning | 3.4. Hồi quy LASSO | Thân Quang Khoát @ 10:46–12:28](https://www.youtube.com/watch?v=6WpU1hsCknk&t=646s)

> Các bài 3.3 (Hồi quy Ridge) và 3.4 (Hồi quy LASSO) của thầy Thân Quang Khoát, dùng tập 67 quan sát 8 chiều: Ridge cho lỗi thấp hơn OLS; LASSO cho nhiều trọng số bằng 0 và lỗi ngang Ridge, tốt hơn OLS.

- [ ] Đã duyệt

### q24 · vi
**Video nào hướng dẫn tự code gradient descent bằng Python cho bài toán dự đoán giá nhà?**

- [Gradient Descent là gì? | Tự học AI từ con số 0 @ 04:42–10:45](https://www.youtube.com/watch?v=f3h5CU1808g&t=282s)

> Video "Gradient Descent là gì? | Tự học AI từ con số 0" của Gà AI: khởi tạo w, b, tính y dự đoán, MSE, đạo hàm dw, db rồi cập nhật với alpha qua nhiều vòng.

- [ ] Đã duyệt

### q25 · en
**Which videos discuss how to choose the learning rate alpha?**

- [#18 Machine Learning Specialization [Course 1, Week 1, Lesson 4] @ 00:01–09:05](https://www.youtube.com/watch?v=k0h8emRAAHE&t=1s)
- [#17 Machine Learning Specialization [Course 1, Week 1, Lesson 4] @ 06:23–07:03](https://www.youtube.com/watch?v=PKm61nrqpCA&t=383s)
- [Gradient Descent là gì? | Tự học AI từ con số 0 @ 06:20–10:45](https://www.youtube.com/watch?v=f3h5CU1808g&t=380s)

> Mainly Andrew Ng's learning-rate video (#18): too small is slow, too large overshoots and may diverge. Video #17 introduces alpha and sets up that question, and the Gà AI gradient descent video shows a too-large alpha blowing up in code.

- [ ] Đã duyệt

### q26 · vi
**Video nào giải thích hồi quy logistic và vai trò của hàm sigmoid?**

- [🧠 Hồi quy logistic là gì? Machine Learning cơ bản @ 00:02–08:23](https://www.youtube.com/watch?v=ZG9ageA0gxg&t=2s)

> Video "Hồi quy logistic là gì? Machine Learning cơ bản" của Gà AI.

- [ ] Đã duyệt

### q27 · vi
**Video nào phân biệt các khái niệm loss, cost và objective?**

- [Hàm Mất Mát (Loss Function) là gì? MSE, MAE, BCE @ 01:50–03:55](https://www.youtube.com/watch?v=YHqFRk38iGs&t=110s)

> Video hàm mất mát của Gà AI: loss là sai lệch trên một mẫu, cost là trung bình trên toàn bộ dữ liệu hoặc một lô, objective là cost cộng thêm các thành phần khác như hàm phạt.

- [ ] Đã duyệt

## So sánh (7)

### ★ q28 · vi · smoke
**Hồi quy Ridge khác hồi quy LASSO thế nào?**

- [Tự học Machine Learning | 3.3. Hồi quy Ridge | Thân Quang Khoát @ 00:00–01:20](https://www.youtube.com/watch?v=-ya_CVVr59w&t=0s)
- [Tự học Machine Learning | 3.3. Hồi quy Ridge | Thân Quang Khoát @ 03:49–06:40](https://www.youtube.com/watch?v=-ya_CVVr59w&t=229s)
- [Tự học Machine Learning | 3.4. Hồi quy LASSO | Thân Quang Khoát @ 00:00–02:12](https://www.youtube.com/watch?v=6WpU1hsCknk&t=0s)
- [Tự học Machine Learning | 3.4. Hồi quy LASSO | Thân Quang Khoát @ 02:13–05:16](https://www.youtube.com/watch?v=6WpU1hsCknk&t=133s)
- [Tự học Machine Learning | 3.4. Hồi quy LASSO | Thân Quang Khoát @ 08:06–09:48](https://www.youtube.com/watch?v=6WpU1hsCknk&t=486s)
- [Biểu đồ Loss vs Degree & Regularization trong Polynomial Regression @ 06:34–08:46](https://www.youtube.com/watch?v=h2J6KvKxNF4&t=394s)

> Ridge phạt chuẩn L2 (miền ràng buộc hình cầu), hàm mục tiêu khả vi nên có nghiệm dạng đóng; LASSO phạt chuẩn L1 (miền hình thoi/đa diện), không khả vi tại một số điểm nên cần thuật toán phức tạp hơn, nhưng hay cho nghiệm thưa (nhiều trọng số bằng 0) nên chọn được thuộc tính, còn Ridge hầu như không cho nghiệm thưa.

- [ ] Đã duyệt

### ★ q29 · vi
**MSE và MAE khác nhau như thế nào?**

- [Hàm Mất Mát (Loss Function) là gì? MSE, MAE, BCE @ 03:54–07:35](https://www.youtube.com/watch?v=YHqFRk38iGs&t=234s)

> MSE bình phương sai số (1, 2, -3 thành 1, 4, 9): mượt, dễ lấy đạo hàm nhưng phạt rất nặng sai số lớn và nhạy với ngoại lệ. MAE lấy trị tuyệt đối: mọi đơn vị sai số như nhau, bền hơn với nhiễu và ngoại lệ.

- [ ] Đã duyệt

### ★ q30 · en
**How does Andrew Ng's explanation of overfitting compare with Thân Quang Khoát's definition of it?**

- [#37 Machine Learning Specialization [Course 1, Week 3, Lesson 4] @ 03:07–08:57](https://www.youtube.com/watch?v=8upNQi-40Q8&t=187s)
- [Tự học Machine Learning | 1.3. Overfitting và Khả năng tổng quát hoá | Thân Quang Khoát @ 11:03–12:51](https://www.youtube.com/watch?v=mzBR0hbN2Uk&t=663s)

> Andrew Ng explains it by example: a high-order polynomial fits the training data almost too well (high variance) and won't generalize. Khoát defines it formally: a function H overfits if some G is worse on training data but better on future data, i.e. good on training data and bad on new data. Both tie it to poor generalization.

- [ ] Đã duyệt

### ★ q31 · vi
**Lựa chọn thuộc tính (feature selection) trong bài của Andrew Ng và khả năng chọn thuộc tính của LASSO trong bài của thầy Khoát khác nhau thế nào?**

- [#38 Machine Learning Specialization [Course 1, Week 3, Lesson 4] @ 00:02–05:43](https://www.youtube.com/watch?v=1kgcON0Eauc&t=2s)
- [Tự học Machine Learning | 3.4. Hồi quy LASSO | Thân Quang Khoát @ 08:59–10:49](https://www.youtube.com/watch?v=6WpU1hsCknk&t=539s)

> Andrew Ng chọn tay (hoặc thuật toán) một tập con đặc trưng để giảm overfitting, với nhược điểm là bỏ đi thông tin. LASSO tự động đưa trọng số của các thuộc tính không quan trọng về 0 trong lúc huấn luyện, nên vừa hiệu chỉnh vừa chọn thuộc tính.

- [ ] Đã duyệt

### ★ q32 · en
**What is the difference between a regression problem and a classification problem?**

- [#9 Machine Learning Specialization [Course 1, Week 1, Lesson 3] @ 02:41–06:13](https://www.youtube.com/watch?v=dLc-lfEEYss&t=161s)

> Regression predicts a number, with infinitely many possible outputs (e.g. a house price); classification predicts one of a small, finite set of categories (e.g. cat vs dog, or which disease).

- [ ] Đã duyệt

### ★ q33 · vi
**Khi λ rất lớn, hồi quy Ridge trong bài của thầy Khoát và hồi quy tuyến tính có hiệu chỉnh của Andrew Ng cho ra hàm như thế nào?**

- [Tự học Machine Learning | 3.3. Hồi quy Ridge | Thân Quang Khoát @ 07:54–09:17](https://www.youtube.com/watch?v=-ya_CVVr59w&t=474s)
- [#39 Machine Learning Specialization [Course 1, Week 3, Lesson 4] @ 05:44–09:04](https://www.youtube.com/watch?v=NIiZZY7nlfU&t=344s)

> Cả hai đều đẩy trọng số về gần 0. Thầy Khoát: w tiến về 0 nên thu được hàm tầm thường f = 0, phán đoán vô nghĩa. Andrew Ng: các w_j gần 0 nhưng b không bị hiệu chỉnh nên f(x) ≈ b, một đường nằm ngang, và mô hình underfit.

- [ ] Đã duyệt

### ★ q34 · vi
**Learning rate quá lớn và quá nhỏ ảnh hưởng thế nào đến gradient descent?**

- [#18 Machine Learning Specialization [Course 1, Week 1, Lesson 4] @ 00:01–06:31](https://www.youtube.com/watch?v=k0h8emRAAHE&t=1s)
- [Gradient Descent là gì? | Tự học AI từ con số 0 @ 06:20–10:45](https://www.youtube.com/watch?v=f3h5CU1808g&t=380s)

> Quá nhỏ: vẫn hội tụ nhưng rất chậm vì mỗi bước rất bé, cần rất nhiều vòng lặp. Quá lớn: bước nhảy vượt qua cực tiểu, chi phí có thể tăng, không hội tụ và thậm chí phân kỳ (như loss tăng vọt trong ví dụ code của Gà AI).

- [ ] Đã duyệt

## Tổng hợp nhiều video (6)

### ★ q35 · vi
**Các video trong kho đề cập những cách nào để giảm overfitting?**

- [#38 Machine Learning Specialization [Course 1, Week 3, Lesson 4] @ 00:02–08:17](https://www.youtube.com/watch?v=1kgcON0Eauc&t=2s)
- [Tự học Machine Learning | 1.3. Overfitting và Khả năng tổng quát hoá | Thân Quang Khoát @ 17:37–18:41](https://www.youtube.com/watch?v=mzBR0hbN2Uk&t=1057s)
- [Biểu đồ Loss vs Degree & Regularization trong Polynomial Regression @ 01:59–11:31](https://www.youtube.com/watch?v=h2J6KvKxNF4&t=119s)
- [#39 Machine Learning Specialization [Course 1, Week 3, Lesson 4] @ 00:01–09:04](https://www.youtube.com/watch?v=NIiZZY7nlfU&t=1s)

> Thu thập thêm dữ liệu; dùng ít đặc trưng hơn / chọn đặc trưng; hiệu chỉnh (regularization) như Ridge (L2), Lasso (L1), ElasticNet để giữ trọng số nhỏ; chọn bậc đa thức phù hợp bằng cross-validation hoặc biểu đồ loss theo bậc.

- [ ] Đã duyệt

### ★ q36 · en
**Across the lectures, what causes a model to overfit?**

- [Tự học Machine Learning | 1.3. Overfitting và Khả năng tổng quát hoá | Thân Quang Khoát @ 11:55–13:47](https://www.youtube.com/watch?v=mzBR0hbN2Uk&t=715s)
- [#37 Machine Learning Specialization [Course 1, Week 3, Lesson 4] @ 03:07–08:57](https://www.youtube.com/watch?v=8upNQi-40Q8&t=187s)
- [#38 Machine Learning Specialization [Course 1, Week 3, Lesson 4] @ 00:02–02:42](https://www.youtube.com/watch?v=1kgcON0Eauc&t=2s)

> A model that is too complex for the data (too many parameters or polynomial features), noisy or erroneous training data, and too little training data — especially many features with few examples.

- [ ] Đã duyệt

### ★ q37 · vi
**Hàm mất mát bình phương sai số (MSE/RSS) được dùng thế nào trong các video về hồi quy tuyến tính?**

- [#11 Machine Learning Specialization [Course 1, Week 1, Lesson 3] @ 05:31–08:32](https://www.youtube.com/watch?v=CFN5zHzEuGY&t=331s)
- [Giải Thích Toán Học Trong Hồi Quy Tuyến Tính | Tự học Machine Learning @ 00:56–02:22](https://www.youtube.com/watch?v=av8UxLsJ0KQ&t=56s)
- [Gradient Descent là gì? | Tự học AI từ con số 0 @ 02:09–04:44](https://www.youtube.com/watch?v=f3h5CU1808g&t=129s)
- [Hàm Mất Mát (Loss Function) là gì? MSE, MAE, BCE @ 03:54–05:43](https://www.youtube.com/watch?v=YHqFRk38iGs&t=234s)
- [Tự học Machine Learning | 3.1. Hồi quy tuyến tính | Thân Quang Khoát @ 15:39–17:51](https://www.youtube.com/watch?v=3dC-_GAs2zI&t=939s)

> Nó đo độ lệch giữa giá trị dự đoán và thực tế bằng tổng (hoặc trung bình) bình phương sai số: Andrew Ng dùng J(w,b) = 1/(2m)·Σ(ŷ-y)²; thầy Khoát gọi tổng là RSS (lỗi thực nghiệm); Gà AI dùng MSE trung bình rồi tối ưu bằng gradient descent. Giá trị càng nhỏ mô hình càng khớp dữ liệu.

- [ ] Đã duyệt

### ★ q38 · vi
**Quy trình huấn luyện một mô hình bằng gradient descent gồm những bước nào?**

- [Giải Thích Toán Học Trong Hồi Quy Tuyến Tính | Tự học Machine Learning @ 02:20–03:17](https://www.youtube.com/watch?v=av8UxLsJ0KQ&t=140s)
- [🧠 Hồi quy logistic là gì? Machine Learning cơ bản @ 06:15–08:23](https://www.youtube.com/watch?v=ZG9ageA0gxg&t=375s)
- [Gradient Descent là gì? | Tự học AI từ con số 0 @ 02:09–03:29](https://www.youtube.com/watch?v=f3h5CU1808g&t=129s)
- [#15 Machine Learning Specialization [Course 1, Week 1, Lesson 4] @ 00:01–03:06](https://www.youtube.com/watch?v=WtlvKq_zxPI&t=1s)

> Khởi tạo tham số (ngẫu nhiên hoặc bằng 0), dự đoán, tính loss, tính đạo hàm riêng (gradient) theo từng tham số, cập nhật tham số = tham số - alpha × gradient, rồi lặp lại cho đến khi hội tụ.

- [ ] Đã duyệt

### ★ q39 · en
**What role does the bias term (b or w0) play in a linear model, and is it regularized?**

- [#11 Machine Learning Specialization [Course 1, Week 1, Lesson 3] @ 00:02–02:38](https://www.youtube.com/watch?v=CFN5zHzEuGY&t=2s)
- [Tự học Machine Learning | 3.1. Hồi quy tuyến tính | Thân Quang Khoát @ 05:30–06:41](https://www.youtube.com/watch?v=3dC-_GAs2zI&t=330s)
- [#39 Machine Learning Specialization [Course 1, Week 3, Lesson 4] @ 02:39–05:46](https://www.youtube.com/watch?v=NIiZZY7nlfU&t=159s)
- [#40 Machine Learning Specialization [Course 1, Week 3, Lesson 4] @ 00:01–03:06](https://www.youtube.com/watch?v=jhrrw8Iuus0&t=1s)
- [Tự học Machine Learning | 3.3. Hồi quy Ridge | Thân Quang Khoát @ 13:16–14:24](https://www.youtube.com/watch?v=-ya_CVVr59w&t=796s)

> It is the intercept: without it the line or hyperplane must pass through the origin, which fits many problems poorly. By convention it is not regularized — Andrew Ng penalizes only w_1..w_n (b's update is unchanged), and many libraries leave w0 out of Ridge's penalty because it depends on the range of y.

- [ ] Đã duyệt

### ★ q40 · vi
**Khả năng tổng quát hóa (generalization) là gì và vì sao quan trọng?**

- [Tự học Machine Learning | 1.3. Overfitting và Khả năng tổng quát hoá | Thân Quang Khoát @ 09:15–11:05](https://www.youtube.com/watch?v=mzBR0hbN2Uk&t=555s)
- [#37 Machine Learning Specialization [Course 1, Week 3, Lesson 4] @ 03:07–06:17](https://www.youtube.com/watch?v=8upNQi-40Q8&t=187s)
- [Tự học Machine Learning | 3.1. Hồi quy tuyến tính | Thân Quang Khoát @ 18:42–19:37](https://www.youtube.com/watch?v=3dC-_GAs2zI&t=1122s)

> Là khả năng dùng tri thức học từ một tập dữ liệu hữu hạn để làm tốt trên dữ liệu mới trong tương lai, không chỉ trên dữ liệu đã thấy. Đây là mục tiêu quan trọng nhất của học máy; mô hình tổng quát hóa kém là bị overfitting.

- [ ] Đã duyệt

## Chéo ngôn ngữ (5)

### ★ q41 · vi · smoke
**Khi tham số đã ở đúng một điểm cực tiểu cục bộ, một bước gradient descent tiếp theo sẽ làm gì với w?**

- [#18 Machine Learning Specialization [Course 1, Week 1, Lesson 4] @ 03:04–06:31](https://www.youtube.com/watch?v=k0h8emRAAHE&t=184s)

> Không làm gì: tại cực tiểu cục bộ đạo hàm bằng 0 nên w được cập nhật thành chính nó (ví dụ w = 5, alpha = 0.1 vẫn ra 5).

- [ ] Đã duyệt

### q42 · vi
**Andrew Ng dùng câu chuyện nào để minh họa underfitting và overfitting?**

- [#37 Machine Learning Specialization [Course 1, Week 3, Lesson 4] @ 06:14–08:57](https://www.youtube.com/watch?v=8upNQi-40Q8&t=374s)

> Truyện cổ tích Goldilocks và ba chú gấu: bát cháo quá nguội, quá nóng và vừa đúng — mô hình tốt là "vừa đúng", không underfit cũng không overfit.

- [ ] Đã duyệt

### q43 · vi
**Trong ví dụ phân loại khối u lành tính hay ác tính, đường biên quyết định thẳng của hồi quy logistic gặp vấn đề gì?**

- [#37 Machine Learning Specialization [Course 1, Week 3, Lesson 4] @ 08:55–11:53](https://www.youtube.com/watch?v=8upNQi-40Q8&t=535s)

> Đường thẳng khớp dữ liệu không tốt, là ví dụ underfitting (high bias). Thêm đặc trưng bậc hai cho biên dạng ellipse thì "vừa đúng"; đa thức bậc rất cao thì overfitting.

- [ ] Đã duyệt

### q44 · vi
**Khi có 100 đặc trưng mà không biết đặc trưng nào quan trọng, regularization xử lý thế nào?**

- [#39 Machine Learning Specialization [Course 1, Week 3, Lesson 4] @ 02:39–05:46](https://www.youtube.com/watch?v=NIiZZY7nlfU&t=159s)

> Phạt tất cả các tham số w_j bằng cách cộng λ/(2m)·Σw_j² vào hàm chi phí, làm co tất cả một chút; thường không phạt b. Chia cho 2m giúp cùng một λ vẫn dùng được khi tập huấn luyện lớn lên.

- [ ] Đã duyệt

### q45 · vi
**Trong ví dụ giá nhà ở Portland, mô hình hồi quy tuyến tính dự đoán căn nhà 1250 feet vuông có giá khoảng bao nhiêu?**

- [#9 Machine Learning Specialization [Course 1, Week 1, Lesson 3] @ 00:02–02:43](https://www.youtube.com/watch?v=dLc-lfEEYss&t=2s)

> Khoảng 220.000 đô la, đọc từ điểm đường thẳng khớp dữ liệu cắt tại 1250 feet vuông.

- [ ] Đã duyệt

## Ngoài kho (5)

### ★ q46 · vi · smoke
**Cơ chế attention trong Transformer hoạt động thế nào?**

- _(không có đoạn nào — câu ngoài kho)_

> Không đủ thông tin: không video nào trong kho nói về Transformer hay attention.

- [ ] Đã duyệt

### q47 · en
**How does a convolutional neural network detect edges in an image?**

- _(không có đoạn nào — câu ngoài kho)_

> Not enough information: no video in the corpus covers convolutional neural networks.

- [ ] Đã duyệt

### q48 · en
**How does the k-means clustering algorithm work?**

- _(không có đoạn nào — câu ngoài kho)_

> Not enough information: no video in the corpus covers k-means clustering.

- [ ] Đã duyệt

### q49 · vi
**Batch gradient descent khác stochastic gradient descent (SGD) như thế nào?**

- _(không có đoạn nào — câu ngoài kho)_

> Không đủ thông tin: các video chỉ trình bày gradient descent cơ bản, không so sánh batch với SGD.

- [ ] Đã duyệt

### q50 · vi
**Random forest khác cây quyết định (decision tree) như thế nào?**

- _(không có đoạn nào — câu ngoài kho)_

> Không đủ thông tin: kho chỉ nhắc cây quyết định như một ví dụ về độ phức tạp mô hình, không có video nào về random forest.

- [ ] Đã duyệt
