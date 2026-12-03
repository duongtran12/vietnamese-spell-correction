# Đồ án sửa lỗi chính tả tiếng Việt — Bản bàn giao dự án

## 1. Tóm tắt

Dự án xây dựng một hệ thống **phát hiện và gợi ý sửa lỗi chính tả tiếng Việt**. Toàn bộ thành phần học máy và mô hình ngôn ngữ phải được nhóm tự xây dựng, tự huấn luyện từ dữ liệu được phép sử dụng và có thể giải trình đầy đủ.

Phạm vi được chốt cho MVP là sửa lỗi ở **cấp độ từ** trong câu tiếng Việt đã được tách từ, ưu tiên các lỗi đánh máy và lỗi chính tả phổ biến. Hệ thống không nhằm thay thế mô hình sinh văn bản lớn, không xử lý mọi lỗi ngữ pháp, và không cam kết hiểu ngữ nghĩa sâu.

Kiến trúc MVP:

1. **BiLSTM detector** tự huấn luyện để ước lượng từ/vị trí nào có khả năng sai trong ngữ cảnh.
2. **Edit Distance candidate generator** sinh các từ ứng viên từ từ điển của tập huấn luyện.
3. **Trigram language model** tự học bằng thống kê để chấm mức phù hợp ngữ cảnh của từng ứng viên.
4. Kết hợp điểm detector, khoảng cách chỉnh sửa, tần suất từ và xác suất trigram để xếp hạng gợi ý.

## 2. Mục tiêu

### 2.1. Mục tiêu chính

- Tự xây dựng một pipeline NLP hoàn chỉnh: thu thập/chuẩn hóa dữ liệu, sinh lỗi, huấn luyện, đánh giá, suy luận và demo.
- Phát hiện được vị trí từ có khả năng sai chính tả trong câu tiếng Việt.
- Sinh và xếp hạng được các phương án sửa hợp lý, trả về ít nhất Top-1 và Top-3.
- Chứng minh kết quả bằng tập test tách biệt, metric rõ ràng và thí nghiệm có thể tái lập.
- Có giao diện Streamlit để nhập câu, xem từ bị nghi sai, các ứng viên và câu sau khi sửa.

### 2.2. Mục tiêu học thuật

- Hiểu và triển khai BiLSTM bằng PyTorch thay vì gọi mô hình có sẵn.
- Hiểu vai trò của ngữ cảnh thông qua mô hình ngôn ngữ trigram thống kê.
- So sánh với baseline đơn giản để chứng minh giá trị của từng thành phần.
- Thực hiện ablation tối thiểu để đo đóng góp của detector và language model.

### 2.3. Ngoài phạm vi MVP

- Sửa ngữ pháp tổng quát, diễn đạt, văn phong hoặc dấu câu phức tạp.
- Sửa lỗi khiến từ sai vẫn là một từ hợp lệ nhưng cần hiểu ngữ nghĩa sâu trong mọi trường hợp.
- Mô hình Transformer, LLM, mô hình sinh, mô hình dịch máy hoặc mô hình pretrained.
- Hỗ trợ thời gian thực ở quy mô sản phẩm lớn.
- Cam kết xử lý hoàn hảo tên riêng, tiếng lóng, mã trộn ngôn ngữ và phương ngữ.

## 3. Ràng buộc tuyệt đối

Đây là các điều kiện không được vi phạm:

- **Train from scratch**: mọi trọng số của BiLSTM phải khởi tạo ngẫu nhiên và được huấn luyện bởi nhóm.
- **Không dùng pretrained** dưới mọi hình thức: không dùng BERT, PhoBERT, viBERT, mBERT, fastText pretrained, word2vec pretrained, GloVe pretrained, pretrained tokenizer/model checkpoint hoặc embedding tải sẵn.
- **Không gọi API AI** để tạo kết quả trong pipeline: không dùng API ChatGPT/OpenAI, Gemini, Claude, Copilot, dịch máy hay dịch vụ sửa chính tả/ngữ pháp bên ngoài.
- Không dùng mô hình đóng hoặc thư viện cung cấp sẵn một bộ sửa lỗi hoàn chỉnh như “hộp đen”.
- Có thể dùng PyTorch và các thư viện xử lý dữ liệu thông thường, nhưng phải tự định nghĩa kiến trúc, loss, vòng lặp train/evaluate và logic suy luận.
- Trigram LM phải được đếm và ước lượng từ chính tập train; từ điển và tần suất từ cũng chỉ được xây từ train.
- Validation và test không được tham gia xây từ điển, sinh thống kê, chọn embedding, fit tokenizer/vocabulary hay điều chỉnh trọng số.
- Mọi nguồn dữ liệu phải được ghi lại nguồn gốc, giấy phép/quyền sử dụng và bước tiền xử lý.

AI có thể được dùng như công cụ hỗ trợ lập trình trong quá trình phát triển nếu quy định môn học cho phép, nhưng **không được là một thành phần chạy trong sản phẩm hoặc tạo nhãn/kết quả không thể giải trình**. Khi chưa rõ, phải hỏi giảng viên và ghi nhận câu trả lời.

## 4. Định nghĩa bài toán và MVP

### 4.1. Đầu vào và đầu ra

Đầu vào: một câu tiếng Việt dạng chuỗi.

Đầu ra:

- Danh sách vị trí/từ bị nghi là sai cùng xác suất hoặc confidence.
- Tối đa `k` ứng viên sửa cho mỗi vị trí, mặc định `k = 3`.
- Câu được sửa tự động theo phương án Top-1, đồng thời cho phép người dùng chọn ứng viên khác.
- Thông tin giải thích cơ bản: khoảng cách edit, tần suất ứng viên và điểm ngữ cảnh.

### 4.2. Các loại lỗi ưu tiên

- Thiếu/thừa/thay một ký tự.
- Hoán đổi hai ký tự kề nhau.
- Lỗi dấu thanh hoặc dấu chữ cái tiếng Việt.
- Nhầm phụ âm/vần phổ biến nếu có bảng nhầm lẫn được nhóm định nghĩa và kiểm chứng.
- Lỗi dính/tách từ chỉ là mục tiêu mở rộng; không đưa vào tiêu chí bắt buộc của MVP nếu tokenizer cấp từ làm bài toán quá phức tạp.

### 4.3. Đơn vị xử lý

MVP xử lý chuỗi thành **token từ**. Cần giữ ánh xạ từ token về khoảng ký tự trong câu gốc để giao diện tô sáng đúng vị trí. Dấu câu được tách thành token riêng hoặc xử lý nhất quán trong toàn bộ pipeline.

## 5. Kiến trúc đã chốt

### 5.1. BiLSTM detector

Nhiệm vụ: gán nhãn nhị phân cho từng token: `CORRECT` hoặc `ERROR`.

Kiến trúc tối thiểu:

```text
token ids
  -> Embedding khởi tạo ngẫu nhiên
  -> BiLSTM (1–2 tầng)
  -> Dropout
  -> Linear theo từng time step
  -> logits [batch, seq_len, 2]
```

Gợi ý cấu hình khởi đầu, phải được chọn bằng validation:

- Vocabulary: chỉ fit trên tập train, có `<PAD>` và `<UNK>`.
- Embedding dimension: 128.
- Hidden size mỗi chiều: 128.
- Số tầng BiLSTM: 1.
- Dropout: 0.2–0.4.
- Loss: weighted cross-entropy hoặc focal loss nếu nhãn lỗi quá mất cân bằng.
- Optimizer: Adam, learning rate khởi đầu `1e-3`.
- Gradient clipping: `1.0`.
- Early stopping theo validation F1 của lớp `ERROR`.

Không nạp embedding bên ngoài. Embedding được học cùng detector từ dữ liệu train.

### 5.2. Edit Distance candidate generator

Nhiệm vụ: với token bị detector đánh dấu, tìm các từ hợp lệ gần nhất trong từ điển train.

Yêu cầu:

- Từ điển lấy **chỉ từ tập train sạch** và lưu kèm tần suất.
- Dùng Levenshtein distance; có thể mở rộng Damerau–Levenshtein để tính hoán đổi ký tự.
- Giới hạn khoảng cách theo độ dài token, ví dụ `1` với từ ngắn và tối đa `2` với từ dài.
- Lọc theo chữ cái đầu, độ dài, âm tiết hoặc bảng nhầm lẫn để giảm không gian tìm kiếm.
- Không lấy từ/cụm từ từ API hoặc từ điển online tại thời điểm suy luận.
- Nếu không có ứng viên đủ tốt, giữ nguyên từ và đánh dấu “không chắc chắn”.

Điểm ứng viên ban đầu có thể gồm:

```text
edit_score(c, x) = - normalized_edit_distance(c, x)
frequency_score(c) = log(1 + count_train(c))
```

### 5.3. Trigram language model tự học thống kê

Nhiệm vụ: đo ứng viên nào phù hợp nhất với ngữ cảnh câu.

Mô hình tính xác suất:

```text
P(w_i | w_{i-2}, w_{i-1})
```

Yêu cầu triển khai:

- Đếm unigram, bigram và trigram chỉ trên corpus train sạch.
- Thêm token biên câu `<s>` và `</s>`.
- Có smoothing để tránh xác suất bằng 0. MVP có thể dùng add-k; phiên bản tốt hơn dùng linear interpolation giữa trigram, bigram và unigram.
- Tham số smoothing/interpolation được chọn trên validation, không chọn trên test.
- Khi thay ứng viên ở vị trí `i`, tính lại log-probability của cửa sổ ngữ cảnh bị ảnh hưởng.

Ví dụ điểm nội suy:

```text
P_interp = λ3 * P_trigram + λ2 * P_bigram + λ1 * P_unigram
λ1 + λ2 + λ3 = 1
```

### 5.4. Xếp hạng cuối

Một công thức MVP dễ giải trình:

```text
score(c) = α * context_log_prob(c)
         + β * edit_score(c, x)
         + γ * frequency_score(c)
```

Trong đó `α, β, γ` được tune bằng validation. Detector quyết định vị trí cần xét; không nên dùng detector confidence như điểm phân biệt ứng viên tại cùng một vị trí trừ khi có thiết kế rõ ràng.

Nếu nhiều lỗi trong một câu, MVP có thể sửa tuần tự từ trái sang phải, mỗi bước cập nhật câu. Hướng mở rộng là beam search qua nhiều vị trí lỗi.

## 6. Pipeline dữ liệu

### 6.1. Dữ liệu sạch

Ưu tiên corpus tiếng Việt có nguồn và quyền sử dụng rõ ràng. Mỗi tài liệu cần metadata tối thiểu: `document_id`, nguồn, loại văn bản và nội dung. Không đưa nguyên văn dữ liệu có hạn chế bản quyền vào repository.

Tiền xử lý đề xuất:

1. Chuẩn hóa Unicode về NFC.
2. Loại hoặc đánh dấu URL, email, emoji, ký tự điều khiển theo quy tắc cố định.
3. Tách câu.
4. Tokenize nhất quán.
5. Lọc câu quá ngắn/quá dài và câu có tỷ lệ ký tự bất thường cao.
6. Giữ bản sạch làm nhãn đích.

Không nên xóa dấu tiếng Việt hoặc lowercase mù quáng. Quyết định về viết hoa phải nhất quán giữa train và inference.

### 6.2. Sinh lỗi tổng hợp

Vì dữ liệu cặp sai–đúng thường ít, MVP có thể tạo lỗi từ câu sạch:

- Chọn token hợp lệ có độ dài phù hợp.
- Áp dụng một phép biến đổi: xóa, thêm, thay, hoán đổi ký tự hoặc biến đổi dấu.
- Không biến đổi token thành chính nó.
- Ghi lại `clean_token`, `noisy_token`, loại lỗi, vị trí và seed.
- Kiểm soát tỷ lệ câu không lỗi và số lỗi/câu để gần tình huống thực tế.

Khởi đầu hợp lý: 50–70% câu có ít nhất một lỗi, chủ yếu một lỗi/câu. Sau đó đánh giá thêm trên tập có phân phối gần thực tế hơn.

### 6.3. Dữ liệu lỗi thật

Nếu thu thập được, tạo một tập lỗi thật nhỏ do người viết hoặc người gán nhãn cung cấp. Dùng tập này làm test bổ sung để đo khoảng cách giữa lỗi tổng hợp và thực tế. Không được dùng chính test lỗi thật để điều chỉnh mô hình.

## 7. Chia train/validation/test và chống leakage

Nguyên tắc quan trọng nhất: **chia dữ liệu sạch trước, sau đó mới sinh lỗi riêng cho từng split**.

Quy trình:

1. Chuẩn hóa và gán `document_id` cho dữ liệu sạch.
2. Loại trùng lặp chính xác và gần trùng trước khi chia.
3. Chia theo tài liệu/nguồn hoặc tác giả, không chia ngẫu nhiên theo từng câu nếu các câu cùng tài liệu có thể rơi vào nhiều split.
4. Tỷ lệ đề xuất: train 80%, validation 10%, test 10%.
5. Sinh lỗi độc lập trên từng split bằng seed cố định khác nhau.
6. Fit vocabulary, từ điển, tần suất và mọi n-gram **chỉ trên train**.
7. Dùng validation để chọn hyperparameter, threshold, smoothing và trọng số ranker.
8. Chỉ chạy test khi thiết kế đã khóa; không sửa mô hình dựa trên test.

Kiểm tra leakage bắt buộc:

- Không có `document_id` xuất hiện ở nhiều split.
- Không có câu chuẩn hóa giống nhau ở nhiều split.
- Báo cáo tỷ lệ near-duplicate giữa các split nếu có.
- Không cache tokenizer/vocabulary từ toàn bộ corpus.
- Tập lỗi sinh từ một câu sạch không được rơi sang split khác với câu đó.

## 8. Chức năng MVP

- Nhập hoặc dán một câu tiếng Việt.
- Tiền xử lý và tokenize đúng như lúc train.
- Tô sáng token bị nghi sai.
- Hiển thị detector confidence.
- Sinh tối đa Top-3 ứng viên cho mỗi lỗi.
- Hiển thị điểm tổng và các thành phần điểm cơ bản.
- Tạo câu sửa Top-1.
- Cho phép người dùng chọn ứng viên khác hoặc giữ nguyên.
- Có chế độ ví dụ mẫu.
- Có trang/thẻ hiển thị metric và giới hạn của mô hình.
- Nạp model artifact cục bộ; không cần Internet khi chạy demo.

## 9. Metric và thiết kế đánh giá

### 9.1. Detector

Báo cáo ở cấp token, tập trung vào lớp `ERROR`:

- Precision.
- Recall.
- F1-score — metric chính.
- Confusion matrix.
- Có thể thêm PR-AUC nếu confidence có ý nghĩa.

Không dùng accuracy làm metric chính vì số token đúng thường áp đảo.

### 9.2. Candidate generator

- Candidate Recall@1, Recall@3, Recall@5: từ đúng có nằm trong danh sách hay không.
- Số ứng viên trung bình mỗi token.
- Thời gian sinh ứng viên trung bình.
- Tỷ lệ không sinh được ứng viên.

### 9.3. Ranker và hệ thống đầu-cuối

- Correction Accuracy@1 trên các vị trí lỗi đã biết.
- Correction Accuracy@3.
- End-to-end token correction precision/recall/F1 khi detector tự chọn vị trí.
- Sentence correction accuracy: tỷ lệ câu sau sửa khớp hoàn toàn câu sạch.
- False correction rate: tỷ lệ từ vốn đúng bị sửa sai.
- Latency trung vị hoặc p95 trên CPU/Colab.

### 9.4. Baseline và ablation

Baseline tối thiểu:

1. Chọn ứng viên có edit distance nhỏ nhất, phá hòa bằng tần suất.
2. Candidate generator + trigram, không dùng BiLSTM khi vị trí lỗi đã biết.

Ablation đề xuất:

- Bỏ trigram để đo vai trò ngữ cảnh.
- Bỏ frequency score.
- So sánh unigram/bigram/trigram.
- So sánh weighted cross-entropy với cross-entropy thường cho detector.

### 9.5. Báo cáo theo loại lỗi

Tách metric theo: xóa, thêm, thay, hoán đổi, lỗi dấu, từ ngắn/dài, từ OOV và câu có một/nhiều lỗi. Điều này giúp giải thích điểm yếu thay vì chỉ đưa một con số tổng.

## 10. Stack công nghệ

- **Google Colab**: môi trường thí nghiệm và huấn luyện có GPU khi cần.
- **Python 3.10+**.
- **PyTorch**: tự định nghĩa dataset, model, loss, optimizer và training loop.
- **pandas / NumPy**: xử lý và phân tích dữ liệu.
- **scikit-learn**: metric, confusion matrix và tiện ích đánh giá; không dùng mô hình pretrained.
- **Streamlit**: giao diện demo.
- **Matplotlib/Seaborn**: biểu đồ báo cáo.
- **pytest**: test cho preprocessing, edit distance, n-gram và inference.
- **Git/GitHub** nếu được phép: quản lý phiên bản; tuyệt đối không commit dữ liệu nhạy cảm hoặc checkpoint quá lớn.

Mọi dependency phải được khóa trong `requirements.txt` hoặc `pyproject.toml`. Demo phải chạy được bằng checkpoint cục bộ đã train bởi nhóm.

### 10.1. Thiết lập môi trường cục bộ

Trên Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` tự chọn nhánh Streamlit tương thích với Python 3.10 hoặc
Python 3.11 trở lên. Các lệnh huấn luyện và demo nên dùng Python trong `.venv`
để không phụ thuộc vào thư viện cài toàn hệ thống.

## 11. Cấu trúc repository đề xuất

```text
vietnamese-spell-correction/
├── README.md
├── AGENT_HANDOFF.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── data.yaml
│   ├── detector.yaml
│   └── ranking.yaml
├── data/
│   ├── README.md
│   ├── raw/                 # không commit nếu bị hạn chế
│   ├── interim/
│   └── processed/
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_train_detector.ipynb
│   └── 03_evaluation.ipynb
├── src/
│   ├── data/
│   │   ├── normalize.py
│   │   ├── split.py
│   │   ├── noise.py
│   │   └── dataset.py
│   ├── models/
│   │   ├── bilstm_detector.py
│   │   └── trigram_lm.py
│   ├── correction/
│   │   ├── edit_distance.py
│   │   ├── candidates.py
│   │   └── ranker.py
│   ├── train_detector.py
│   ├── evaluate.py
│   └── inference.py
├── app/
│   └── streamlit_app.py
├── tests/
│   ├── test_normalize.py
│   ├── test_split.py
│   ├── test_noise.py
│   ├── test_candidates.py
│   ├── test_trigram_lm.py
│   └── test_inference.py
├── artifacts/
│   ├── README.md
│   ├── vocabulary.json
│   ├── trigram_counts.*
│   └── detector.pt
├── reports/
│   ├── figures/
│   └── final_report.md
└── scripts/
    ├── prepare_data.py
    ├── train.py
    └── run_demo.py
```

Notebook dùng để khám phá và trình bày; logic cốt lõi phải nằm trong `src/` để test và tái sử dụng được.

## 12. Roadmap 5 tuần

### Tuần 1 — Chốt dữ liệu và nền móng

- Xác minh quy định môn học và nguồn dữ liệu được phép.
- Viết data card ngắn: nguồn, giấy phép, quy mô, rủi ro.
- Xây normalization, sentence splitting, tokenization và kiểm tra thống kê.
- Chia dữ liệu theo document trước khi sinh lỗi.
- Cài seed, logging, config và cấu trúc repository.
- Hoàn thành baseline edit distance + tần suất đầu tiên.

**Mốc bàn giao:** pipeline dữ liệu nhỏ chạy end-to-end, test chống leakage qua.

### Tuần 2 — Noise generator và trigram LM

- Cài các phép sinh lỗi và lưu metadata loại lỗi.
- Kiểm tra thủ công mẫu lỗi, tránh lỗi không hợp lệ/quá phi thực tế.
- Xây unigram/bigram/trigram counts và smoothing.
- Xây candidate generator có cache/index đơn giản.
- Đánh giá candidate Recall@k và baseline ranking.

**Mốc bàn giao:** khi biết trước vị trí lỗi, từ đúng xuất hiện trong Top-k với tỷ lệ đủ dùng.

### Tuần 3 — BiLSTM detector

- Xây vocabulary chỉ từ train và PyTorch Dataset/DataLoader.
- Cài BiLSTM detector, masking padding, weighted loss và training loop.
- Theo dõi train/validation loss, precision, recall, F1.
- Lưu best checkpoint theo validation F1.
- Error analysis theo loại lỗi và độ dài từ.

**Mốc bàn giao:** detector tốt hơn baseline từ điển/OOV trên validation và tái lập được bằng seed.

### Tuần 4 — Tích hợp và đánh giá

- Tích hợp detector → candidates → trigram ranker.
- Tune threshold và `α, β, γ` trên validation.
- Chạy baseline, ablation và đánh giá end-to-end.
- Kiểm tra latency, false correction và trường hợp không chắc chắn.
- Khóa thiết kế, sau đó chạy test chính thức một lần.

**Mốc bàn giao:** bảng metric chính, error analysis và artifact mô hình đã khóa.

### Tuần 5 — Demo, báo cáo và diễn tập

- Xây Streamlit UI và các câu ví dụ có/không có lỗi.
- Hoàn thiện README chạy lại thí nghiệm và demo.
- Viết báo cáo: bài toán, dữ liệu, mô hình, metric, kết quả, giới hạn.
- Kiểm tra trên máy/môi trường sạch, không Internet.
- Chuẩn bị slide, phân chia phần trình bày và câu hỏi phản biện.

**Mốc bàn giao:** demo chạy ổn định, báo cáo đầy đủ và toàn bộ kết quả có thể truy vết.

## 13. Rủi ro và cách giảm thiểu

### Dữ liệu lỗi tổng hợp khác lỗi thật

- Giảm thiểu: thiết kế noise dựa trên thống kê/quan sát thực tế, gán nhãn một tập lỗi thật nhỏ, báo cáo riêng kết quả synthetic và real-world.

### Mất cân bằng nhãn detector

- Giảm thiểu: weighted loss/focal loss, sampling hợp lý, threshold theo validation và dùng F1 lớp lỗi thay cho accuracy.

### Từ đúng không có trong từ điển train

- Giảm thiểu: báo cáo OOV, không ép sửa khi confidence thấp, mở rộng corpus hợp lệ thay vì lấy dữ liệu từ test.

### Candidate generation chậm

- Giảm thiểu: chia index theo độ dài/chữ đầu, cache kết quả, giới hạn edit distance và benchmark latency.

### Trigram thưa và không hiểu ngữ nghĩa xa

- Giảm thiểu: smoothing/interpolation, phân tích giới hạn rõ ràng, không tuyên bố khả năng ngoài phạm vi.

### Detector sửa nhầm từ đúng

- Giảm thiểu: tune threshold theo false correction rate, yêu cầu margin điểm đủ lớn trước khi tự sửa, cho phép “giữ nguyên”.

### Leakage do sinh lỗi trước khi chia

- Giảm thiểu: khóa pipeline chia theo document trước; có test tự động kiểm tra document/câu trùng giữa split.

### Vi phạm yêu cầu “tự xây dựng”

- Giảm thiểu: lưu log dependency và provenance, không dùng checkpoint/embedding pretrained, mô tả rõ mọi thuật toán, xin xác nhận giảng viên nếu có điểm mơ hồ.

### Thiếu thời gian/GPU

- Giảm thiểu: giữ BiLSTM nhỏ, bắt đầu từ subset, early stopping, cache preprocessing và ưu tiên MVP trước các phần mở rộng.

## 14. Tiêu chí nghiệm thu

Đồ án được xem là đạt MVP khi thỏa toàn bộ điều kiện sau:

### Tuân thủ

- Có bằng chứng BiLSTM được khởi tạo và train from scratch.
- Không có pretrained model/embedding/tokenizer và không có API AI trong runtime.
- Có danh sách nguồn dữ liệu, giấy phép/quyền sử dụng và dependency.

### Dữ liệu

- Pipeline chuẩn hóa, chia split và sinh lỗi chạy lại được bằng config/seed.
- Không có document hoặc câu trùng chính xác giữa train/validation/test.
- Vocabulary, từ điển và n-gram chỉ fit từ train.

### Mô hình

- Detector BiLSTM train/evaluate được, có best checkpoint và log metric.
- Candidate generator dùng edit distance và đo được Recall@k.
- Trigram LM có smoothing, có unit test xác suất/score cơ bản.
- Ranker kết hợp ngữ cảnh, edit distance và tần suất với trọng số chốt từ validation.

### Đánh giá

- Báo cáo precision/recall/F1 của detector, Candidate Recall@k, correction accuracy và false correction rate.
- Có ít nhất một baseline và một ablation.
- Có error analysis theo loại lỗi, ví dụ thành công/thất bại và giới hạn.
- Test chỉ được dùng sau khi khóa thiết kế.

### Sản phẩm

- Streamlit demo chạy cục bộ từ lệnh được ghi trong README dự án.
- Demo nhận câu, tô lỗi, đưa Top-3 và sinh câu sửa Top-1.
- Có cơ chế giữ nguyên khi không chắc chắn.
- Demo chạy không cần Internet sau khi đã có artifact.

### Tái lập

- Một thành viên khác có thể cài dependency, chuẩn bị dữ liệu, train/evaluate và chạy demo theo tài liệu.
- Config, seed, phiên bản code và artifact dùng trong báo cáo được ghi lại.

Ngưỡng số cụ thể (ví dụ F1 tối thiểu) chỉ nên chốt sau khi có baseline tuần 1–2. Một mục tiêu nội bộ hợp lý là hệ thống cuối phải cải thiện rõ ràng so với baseline edit-distance-only trên validation và test; không đặt ngưỡng tùy ý rồi vô tình tối ưu vào test.

## 15. Thứ tự ưu tiên khi phải cắt phạm vi

1. Giữ pipeline dữ liệu sạch và chống leakage.
2. Giữ detector BiLSTM, edit-distance candidates và trigram ranker.
3. Giữ metric, baseline, test và khả năng tái lập.
4. Giữ Streamlit demo tối giản.
5. Cắt beam search, lỗi dính/tách từ, dashboard đẹp và tối ưu nâng cao trước.

## 16. Quy ước làm việc đề xuất

- Mỗi thí nghiệm có config, seed, mã commit và thư mục kết quả riêng.
- Không chỉnh tay file test hoặc metric sau khi chạy.
- Viết unit test ngay cho normalization, split, noise, edit distance và n-gram.
- Mỗi quyết định kỹ thuật ghi ngắn vào `reports/decision_log.md`.
- Không commit dữ liệu gốc/checkpoint nếu giấy phép hoặc dung lượng không phù hợp.
- Trước khi thêm thư viện hoặc tài nguyên, kiểm tra nó có chứa mô hình/embedding pretrained hay không.

## 17. Trạng thái triển khai

### Mốc 1 — Nền tảng pipeline dữ liệu

Đã triển khai:

- Cấu hình split, seed và sinh lỗi trong `configs/data.yaml`.
- Chuẩn hóa Unicode NFC và tokenization có ánh xạ character span.
- Chia train/validation/test theo `document_id` với kiểm tra leakage.
- Sinh lỗi token có seed, metadata và các phép xóa, thêm, thay, đảo ký tự, biến đổi dấu.
- Unit test và smoke test cho pipeline dữ liệu giả.

Chạy kiểm thử từ thư mục gốc của dự án:

```bash
python -m pytest -q
```

### Mốc 2 — Schema và chuẩn bị dữ liệu

Đã triển khai:

- Schema JSONL có kiểm tra cho dữ liệu sạch và dữ liệu noisy đã căn chỉnh token.
- Loại câu trùng chính xác sau khi chuẩn hóa Unicode và khoảng trắng.
- Kiểm tra trùng câu và `document_id` giữa các split.
- Xây vocabulary cùng tần suất token chỉ từ train, có `<PAD>` và `<UNK>`.
- Script chuẩn bị dữ liệu xuất các split, vocabulary và báo cáo thống kê.

```bash
python -m scripts.prepare_data --input data/raw/corpus.jsonl
```

### Mốc 3 — Baseline Edit Distance

Đã triển khai:

- Levenshtein và unrestricted Damerau–Levenshtein từ đầu.
- Từ điển tần suất chỉ lấy token chữ cái từ tập train sạch.
- Candidate generator có index theo độ dài và giới hạn khoảng cách theo độ dài token.
- Baseline xếp hạng theo edit distance, sau đó phá hòa bằng tần suất train.
- Đánh giá Recall@1/3/5 toàn bộ và riêng target in-vocabulary, OOV rate, tỷ lệ không có ứng viên, số ứng viên và latency.

```bash
python -m scripts.evaluate_candidates \
  --train data/processed/train.jsonl \
  --evaluation data/processed/validation.jsonl
```

### Mốc 4 — Trigram Language Model và Context Ranker

Đã triển khai:

- Unigram, bigram và trigram counts chỉ fit trên câu sạch của train.
- Add-k smoothing và linear interpolation có cấu hình.
- Chấm log-probability cho đúng cửa sổ bị ảnh hưởng khi thay một token.
- Ranker kết hợp context, edit distance và log-frequency.
- So sánh Accuracy@1/3 với baseline edit-distance-only.
- Lưu artifact mô hình thống kê để dùng offline.

Các trọng số và hệ số interpolation trong `configs/ranking.yaml` hiện là cấu hình khởi đầu. Chúng phải được chọn trên validation sau khi có corpus thật và không được điều chỉnh theo test.

```bash
python -m scripts.train_language_model --train data/processed/train.jsonl

python -m scripts.evaluate_ranker \
  --train data/processed/train.jsonl \
  --evaluation data/processed/validation.jsonl
```

### Mốc 5 — BiLSTM Detector

Đã triển khai:

- PyTorch Dataset/DataLoader với `<UNK>`, padding mask và label padding an toàn.
- Embedding ngẫu nhiên, BiLSTM hai chiều, dropout và token classifier.
- Weighted cross-entropy cho mất cân bằng nhãn, gradient clipping và early stopping.
- Chọn checkpoint theo validation F1 của lớp `ERROR`.
- Checkpoint lưu vocabulary, cấu hình, class weights, metric và provenance train-only.

Ngưỡng `error_threshold: 0.5` trong cấu hình là giá trị khởi đầu. Ngưỡng chính thức phải được chọn trên validation và khóa trước khi chạy test.

```bash
python -m scripts.train_detector \
  --train data/processed/train.jsonl \
  --validation data/processed/validation.jsonl \
  --vocabulary data/processed/vocabulary.json
```

Chỉ đánh giá test sau khi thiết kế, threshold và hyperparameter đã được khóa bằng validation:

```bash
python -m scripts.evaluate_detector \
  --checkpoint artifacts/detector.pt \
  --data data/processed/test.jsonl \
  --output reports/detector_test.json
```

### Mốc 6 — Inference end-to-end

Đã triển khai:

- Kết nối BiLSTM detector, edit-distance candidates và Trigram ranker.
- Sửa tuần tự từ trái sang phải và cập nhật ngữ cảnh sau mỗi thay đổi.
- Giữ nguyên token khi detector confidence hoặc rank margin chưa đạt ngưỡng.
- Bảo toàn khoảng trắng và dấu câu bằng character span của câu gốc.
- Trả về Top-3 cùng detector confidence và từng thành phần điểm.
- Đánh giá detection F1, correction F1, Accuracy@1/3, sentence accuracy và false-correction rate.

```bash
python -m scripts.correct_text "Hôm nay tôi đi hộc." \
  --detector artifacts/detector.pt \
  --vocabulary data/processed/vocabulary.json \
  --trigram artifacts/trigram_lm.json
```

Các ngưỡng trong `configs/inference.yaml` phải được chọn trên validation và khóa trước khi đánh giá test.

### Mốc 7 — Data card và corpus audit

Đã triển khai:

- Data card ghi nguồn, giấy phép, vai trò và quy trình phê duyệt corpus.
- Vietnamese Wikipedia được đề xuất làm corpus sạch để huấn luyện.
- ViLexNorm được đề xuất làm tập lỗi thật bổ sung và báo cáo riêng.
- Audit Unicode NFC, duplicate ID, exact duplicate, near-duplicate, URL, email, độ dài và ký tự bất thường.

```bash
python -m scripts.audit_data \
  --input data/raw/corpus.jsonl \
  --output reports/data_audit.json
```

### Mốc 8 — Wikipedia dump converter

Đã triển khai:

- Đọc streaming Wikimedia XML và XML.BZ2 để không nạp toàn bộ dump vào RAM.
- Chỉ giữ main namespace, bỏ redirect và trang ngoài nội dung bài viết.
- Loại template, bảng, reference, media/category link và wiki markup bằng parser rule-based.
- Tách câu, lọc độ dài và tỷ lệ ký tự chữ cái.
- Giữ `document_id`, tiêu đề bài viết và `sentence_id` ổn định.
- Ghi SHA-256, dump date, source URL, parser version và thống kê chuyển đổi.

```bash
python -m scripts.convert_wikipedia_dump \
  --input data/raw/viwiki-DATE-pages-articles.xml.bz2 \
  --source-url https://dumps.wikimedia.org/viwiki/DATE/FILE.xml.bz2 \
  --dump-date DATE
```

### Mốc 9 — Real-data smoke experiment

Đã chạy toàn bộ pipeline trên một shard chính thức của Vietnamese Wikipedia dump `20261101`:

- 127 documents, 2.803 câu và 68.106 token sau chuyển đổi.
- Candidate Recall@5 trên validation: 77,78%.
- Trigram ranker nâng Accuracy@1 từ 57,04% lên 65,19%.
- BiLSTM detector validation ERROR-F1: 29,48%.
- End-to-end correction F1: 26,64%.
- False-correction rate: 5,65%.

Chi tiết và giới hạn của thí nghiệm nằm trong `reports/VIWIKI_SMOKE_20261101.md`. Test split vẫn chưa được sử dụng.

### Mốc 10 — Near-duplicate filtering

Đã triển khai:

- Loại near-duplicate toàn corpus trước khi chia document.
- So sánh trong block theo độ dài và tiền tố token để kiểm soát chi phí.
- Giữ bản xuất hiện đầu tiên và ghi threshold, số phép so sánh, số record bị loại.
- Dừng pipeline nếu vượt giới hạn so sánh thay vì tạo split mới chưa deduplicate đầy đủ.

### Mốc 11 — Safe inference guards

Đã triển khai:

- Luôn thêm phương án giữ nguyên vào danh sách xếp hạng.
- Không còn ép token OOV phải đổi thành từ gần nhất.
- Xếp hạng thêm ứng viên casefold và khôi phục kiểu viết hoa khi hiển thị.
- Dùng rank margin đã tune `0.75` để giảm sửa nhầm token đúng.
- Dùng margin riêng `0.5` cho ứng viên chỉ khác dấu và `0.3` khi từ viết hoa đầu câu.
- Thêm prior giữ nguyên và ưu tiên ứng viên chỉ khác dấu khi phù hợp.

### Mốc 12 — Retrain sau near-dedup và tune inference

Đã hoàn thành:

- Huấn luyện lại Trigram LM và BiLSTM từ đầu trên split đã lọc near-duplicate.
- Thêm cache cho candidate generator để tái sử dụng kết quả sinh ứng viên.
- Thêm `scripts/tune_inference.py` để quét detector threshold và rank margin trên validation.
- Chọn `detector_threshold=0.6` và `minimum_rank_margin=0.75` với giới hạn false-correction rate tối đa 2%.
- Validation Correction F1 đạt 47,79%, Sentence Accuracy đạt 55,56% và false-correction rate còn 0,58%.
- Giữ nguyên test split, chưa dùng để tune hoặc báo cáo kết quả cuối.

Chi tiết nằm trong `reports/VIWIKI_SMOKE_DEDUP_20261101.md`.

### Mốc 13 — Streamlit demo

Đã triển khai giao diện chạy hoàn toàn cục bộ:

- Nhập câu bất kỳ hoặc chọn câu ví dụ.
- Tô đỏ token được sửa và tô vàng token bị nghi sai nhưng được giữ nguyên.
- Hiển thị detector confidence, Top-3, từ áp dụng và trạng thái quyết định.
- Hiển thị điểm tổng, điểm ngữ cảnh, edit score, tần suất và khoảng cách.
- Cho phép người dùng chọn ứng viên khác hoặc giữ nguyên token.
- Hiển thị metric validation và giới hạn của mô hình.
- Kiểm tra artifact trước khi nạp và không yêu cầu Internet khi chạy.

Chạy từ thư mục gốc của dự án:

```bash
streamlit run app/streamlit_app.py
```

Demo ưu tiên checkpoint `viwiki-vsec-typing-augmented-detector.pt` khi có trên
máy; nếu chưa có, dùng checkpoint VSEC thích nghi trước đó. Cả hai dùng
`configs/inference_vsec_adapted.yaml` (detector threshold 0,80; 20 ứng viên).
Nếu có thêm `artifacts/viwiki-vsec-mixed-trigram.json`, demo dùng mô hình
ngữ cảnh đã học từ cả Wikipedia train và VSEC train.
Nếu chưa có checkpoint này, demo dùng bản expanded-2000. Các tệp dữ liệu và
checkpoint được Git bỏ qua; mỗi thành viên cần tạo chúng trên máy mình.

Artifact cho bản thích nghi:

```text
artifacts/viwiki-vsec-adapted-detector.pt
artifacts/viwiki-vsec-typing-augmented-detector.pt  # bản mới, được ưu tiên
data/processed/viwiki-20261101-expanded-2000/vocabulary.json
artifacts/viwiki-vsec-mixed-trigram.json
```

Giao diện tự nạp artifact cục bộ và không hiển thị đường dẫn kỹ thuật.
Người dùng nhập câu, xem kết quả, rồi có thể mở phần chi tiết để kiểm tra
và chọn gợi ý khác. Khi cần thử artifact ở vị trí khác, dùng
`python -m scripts.correct_text` với các tham số `--detector`,
`--vocabulary` và `--trigram`.
Nguồn VSEC và cách tái tạo checkpoint nằm trong
`reports/VSEC_ADAPTATION_20261128.md`. Với mô hình trigram kết hợp, chỉ số VSEC
trong giao diện được đo trên toàn bộ 810 câu validation, chưa phải test cuối.
`reports/RARE_TOKEN_RESCUE_20261128.md` ghi thêm cơ chế kiểm tra từ hiếm,
giúp sửa toàn bộ câu ví dụ mặc định, cùng kết quả tăng trên VSEC và đánh đổi
nhỏ về sửa nhầm trên Wikipedia.

### Mở rộng lỗi gõ lặp và chuỗi Telex chưa chuyển đổi

`configs/inference_vsec_adapted.yaml` bật `enable_typing_patterns`. Bộ sinh ứng
viên giờ rút gọn chuỗi ký tự bị lặp và tra các dạng gõ Telex tương ứng với **mọi
từ trong từ điển train**. Ví dụ, chuỗi gõ `ddang`, `tieengs` hoặc lặp nhiều
phím có thể tìm lại từ đích dù khoảng cách Damerau–Levenshtein vượt quá 2.
Ứng viên vẫn được chấm bằng trigram và chỉ tự áp dụng khi vượt ngưỡng điểm;
từ đã có trong từ điển train không nhận thêm ưu tiên lỗi gõ. Không có danh
sách thay thế cố định cho các câu demo và không dùng dữ liệu validation/test
để lập chỉ mục.

Bản mở rộng tiếp theo nhận cả phím `w` gõ ở cuối âm tiết thay vì sát nguyên âm
(ví dụ `Hungww`), và tra dạng không dấu sau khi rút gọn một chuỗi phím lặp dài
(ví dụ `gioiiiii`). Dạng không dấu có thể khớp nhiều từ, nên hệ thống chỉ xem
lại sau khi sửa các từ lân cận để trigram có ngữ cảnh tốt hơn; chỉ tự sửa khi
ứng viên đứng đầu vượt ngưỡng và xuất hiện đủ trong từ điển train.

Trên **810 câu VSEC validation**, F1 sửa lỗi tăng từ 44,74% lên 45,27%, độ
đúng cả câu từ 27,41% lên 27,90%; tỷ lệ sửa nhầm từ đúng giữ nguyên 0,253%.
Trên 160 lỗi gõ tạo theo quy tắc từ các từ sạch trong **Wikipedia
validation** (seed 73), số trường hợp có đáp án trong Top-20 tăng từ 0/40 lên
40/40 với lặp phím, từ 13/40 lên 40/40 với Telex, từ 0/40 lên 39/40 với `w`
gõ muộn và từ 0/40 lên 40/40 với lặp phím kèm thiếu dấu. Đây là phép đo *độ phủ ứng
viên*, chưa phải độ chính xác sửa cả câu; báo cáo nằm ở
`reports/typing-patterns-vsec-validation.json` và
`reports/typing-patterns-candidate-validation.json`. Có thể lặp lại phép đo
ứng viên bằng `python -m scripts.evaluate_typing_candidates` với tham số
`--data` (Wikipedia validation), `--vocabulary` và `--output`.

Trên mẫu 200 câu Wikipedia validation (seed 73), F1 sửa lỗi là 66,67% so với
67,54% trước thay đổi (76 thay vì 77 từ sửa đúng trên 127 lỗi); tỷ lệ sửa nhầm
từ đúng giữ nguyên 0,346%. Kết quả được lưu tại
`reports/typing-patterns-wiki-validation-sample.json`. Đây là một đánh đổi
nhỏ cần theo dõi khi huấn luyện và chọn ngưỡng ở vòng sau.

Vòng mở rộng `w` và xem lại ngữ cảnh giữ nguyên F1 trên hai tập validation
thật so với bản sửa lỗi gõ ngay trước đó; lợi ích của vòng này là độ phủ thêm
cho các lỗi gõ nặng. Hai câu kiểm tra nhiều lỗi trong giao diện đã được thử
lại với cấu hình mặc định và sửa đúng toàn câu.

Giới hạn còn lại: chuỗi Telex sai thêm ký tự không theo quy tắc, lỗi tách/dính
token và từ ngoài từ điển train có thể vẫn không sửa được.

### Vòng cải thiện tự tạo lỗi — 2026-12-01

`scripts/auto_typo_audit.py` tạo lỗi theo 9 nhóm từ **câu sạch trong Wikipedia
validation**, chạy toàn bộ pipeline rồi ghi cho từng nhóm: số câu sửa đúng,
độ phủ ứng viên, xác suất phát hiện và lý do thất bại. Dùng cùng `seed=73` và
12 câu mỗi nhóm để so trước–sau; 24 câu sạch riêng kiểm tra sửa nhầm. Đây là
bộ thử khám phá, không phải tập test cuối hoặc ước lượng độ chính xác tổng quát.

`scripts/build_typing_train.py` chỉ đọc **VSEC train** và **Wikipedia train**,
tạo thêm 4.000 câu lỗi (1.000 câu cho mỗi nhóm lặp phím, Telex, `w` gõ muộn,
lặp phím kèm thiếu dấu). BiLSTM mới được huấn luyện từ khởi tạo ngẫu nhiên
trên 6.819 câu VSEC train cùng 4.000 câu này; checkpoint và dữ liệu sinh ra
được Git bỏ qua. Không dùng validation/test để sinh từ điển hoặc huấn luyện.

Từ báo cáo tự động, nhóm phát hiện bộ lọc cũ loại toàn bộ ứng viên sửa chữ
nếu đã có ứng viên đổi dấu. Bỏ bộ lọc cứng và để trigram chấm đủ ứng viên
giúp câu `xuất ắc` sửa thành `xuất sắc`. Trên 108 câu lỗi tự tạo, số câu sửa
đúng của cấu hình cũ là **72**, bản sửa bộ lọc với checkpoint cũ là **82**, và
checkpoint mới với ngưỡng cuối là **80**; số từ sửa nhầm trong 24 câu sạch tương ứng **4, 3,
3**. Nhóm sai dấu trong mẫu nhỏ này giảm từ 9/12 xuống 7/12, nên vẫn cần
theo dõi khi mở rộng dữ liệu.

Trên **810 câu VSEC validation**, checkpoint mới đạt F1 sửa lỗi **58,14%**,
độ đúng cả câu **40,99%**, tỷ lệ sửa nhầm từ đúng **0,253%**; bản trước vòng
này là **45,27%**, **27,90%**, **0,253%**. Trên mẫu **200 câu Wikipedia
validation** (seed 73), F1 sửa lỗi là **68,97%** so với **66,67%** trước vòng
này; tỷ lệ sửa nhầm là **0,428%** so với **0,346%**. Ngưỡng kiểm tra lại từ
hiếm 0,15 và biên điểm 2,8 giúp câu ví dụ mặc định sửa đủ `Hộm`, `hộc`,
`ngử`; việc nới ngưỡng được đo lại trên cả hai bộ validation. Đây đều là số liệu
validation, chưa dùng tập test cuối. Các báo cáo chi tiết nằm trong
`reports/auto-typo-*.json` và `reports/typing-augmented-detector-training.json`.

Tái tạo tập train mở rộng và checkpoint:

```powershell
python -m scripts.build_typing_train --base-train data/processed/vsec/train.jsonl --clean-train data/processed/viwiki-20261101-expanded-2000/train.jsonl --vocabulary data/processed/viwiki-20261101-expanded-2000/vocabulary.json --output data/processed/typing-augmented-train.jsonl --report reports/typing-augmented-train.json --max-augmented 4000
python -m scripts.train_detector --train data/processed/typing-augmented-train.jsonl --validation data/processed/vsec/validation.jsonl --vocabulary data/processed/viwiki-20261101-expanded-2000/vocabulary.json --config configs/detector_typing_augmented.yaml --checkpoint artifacts/viwiki-vsec-typing-augmented-detector.pt --report reports/typing-augmented-detector-training.json --device cpu
```

Sau khi có đầy đủ dữ liệu và mô hình ngữ cảnh cục bộ, có thể chạy **một lệnh**
để lặp lại toàn bộ vòng sinh lỗi, train, đánh giá VSEC/Wikipedia và phân tích
9 nhóm lỗi:

```powershell
python -m scripts.run_improvement_cycle
```

Lệnh này giữ checkpoint đang dùng nếu F1 VSEC không tăng, F1 Wikipedia giảm
quá 2 điểm phần trăm hoặc tỷ lệ sửa nhầm VSEC tăng quá 0,1 điểm phần trăm.
Nếu đạt các ngưỡng, nó lưu bản cũ với đuôi `.previous.pt`, cập nhật checkpoint
mặc định và hai báo cáo validation cho giao diện. Báo cáo chi tiết của vòng
chạy nằm tại `reports/auto-typo-cycle-summary.json`; việc thêm kiểu lỗi mới
vào bộ sinh lỗi vẫn cần được lập trình và kiểm tra riêng.

### Mốc 13b — Sửa lỗi gõ lặp và từ đúng sai ngữ cảnh

Hai kiểu lỗi còn sót được xử lý ở tầng suy luận, không thêm danh sách thay thế
cố định và không train bằng câu demo:

- Với từ ngoài từ điển có mẫu gõ Telex và lặp phím, so ứng viên tốt nhất với
  từ gốc, đồng thời yêu cầu ứng viên vượt ứng viên thứ hai. Cách này cho phép
  sửa các chuỗi như `ddepjjj` khi detector đã nghi ngờ lỗi nhưng biên điểm giữa
  hai ứng viên hợp lệ còn nhỏ.
- Với từ có trong từ điển nhưng dùng sai dấu trong câu, kiểm tra các biến thể
  cùng chữ gốc khi mô hình ngữ cảnh có lợi thế đủ lớn. Chỉ thay khi cặp từ mới
  đã gặp trong dữ liệu train ít nhất hai lần và cặp từ gốc chưa gặp. Ví dụ
  `đẹp trái` có thể thành `đẹp trai`; một từ hợp lệ đứng riêng lẻ không tự động
  bị coi là lỗi.

Trên mẫu 200 câu Wikipedia validation (seed 73), F1 **68,97% →
69,46%** và tỷ lệ sửa nhầm **0,43% → 0,51%**. Đây là đánh đổi: kiểm tra từ
hợp lệ cứu thêm lỗi thực nhưng cũng có thể sửa nhầm câu đúng. Các số liệu
validation, không phải test cuối; báo cáo mới nằm trong
`reports/context-recheck-*.json`. Hai ngưỡng mới ở
`configs/inference_vsec_adapted.yaml` có thể chỉnh theo yêu cầu ưu tiên độ
chính xác hay độ bao phủ.

Trên **toàn bộ 810 câu VSEC validation**, F1 sửa lỗi **58,14% → 62,75%**,
độ đúng cả câu **40,99% → 46,30%**, tỷ lệ sửa nhầm **0,253% → 0,31%**.
Giao diện đọc báo cáo toàn bộ này và báo cáo Wikipedia 200 câu ở trên.

### Mốc 13c — Tìm phím Telex gần đúng

Bộ từ điển được lập từ **train** nay hỗ trợ tìm các chuỗi phím Telex cách
nhau tối đa một phép chèn, xóa, thay hoặc đảo phím, sau khi rút gọn phím bị
lặp. Nó cũng nhận dạng chuỗi trộn chữ tiếng Việt đã có dấu với phím Telex
chưa chuyển. Nhờ đó, ứng viên như `học`, `đẹp`, `đi`, `sẽ` có thể được tìm thấy
cho các lỗi gõ dài hoặc từ hiếm trùng một từ khác trong từ điển.

Bước cứu lỗi này chỉ xét từ có tần suất train thấp, đòi lợi thế ngữ cảnh,
bằng chứng cặp từ trong dữ liệu train và loại các cặp gốc đã từng gặp.
Ứng viên không được lấy từ câu validation hay một danh sách thay thế cố định.
Hai câu thử có nhiều lỗi trong ảnh của người dùng hiện được sửa đủ. Trên
mẫu 200 câu Wikipedia validation (seed 73), F1 sửa lỗi **69,46% → 70,12%**;
tỷ lệ sửa nhầm **0,51% → 0,63%**. Trên cùng mẫu 200 câu VSEC validation,
F1 **67,18% → 68,92%**, độ đúng cả câu **52,5% → 56,0%**, tỷ lệ sửa nhầm
**0,19% → 0,28%**. Đây là kết quả validation, không phải test cuối.
Trên **toàn bộ 810 câu VSEC validation**, F1 **62,75% → 65,94%**,
độ đúng cả câu **46,30% → 50,62%**, tỷ lệ sửa nhầm **0,31% → 0,38%**.
Các báo cáo nằm trong `reports/fuzzy-typing-*.json`; có thể tắt bước mới bằng
cách bỏ `fuzzy_typing_context_margin` khỏi
`configs/inference_vsec_adapted.yaml`.

### Mốc 13d — Lỗi Telex nhiều phím và ngữ cảnh hai từ

Bổ sung rút gọn nhiều phím dấu bị gõ lặp, thử dịch phím `w` lệch vị trí và
giữ cặp nguyên âm `aa/ee/oo` khi so ứng viên. Khi hai token liền nhau đều
nhiễu, hệ thống chấm cả cặp bằng trigram đã học từ train, thay vì quyết định
từng token trước khi token kế bên được sửa. Nhờ vậy các câu thử như
`tunwgfjfgg → từng`, `ngamwss → ngắm` và `homo nayyy → hôm nay` được xử lý
không cần bảng thay thế cho các từ này. Cả ba câu trong ảnh đã được chạy lại;
quy tắc giữ `aa/ee/oo` cũng giúp phân biệt `dậy/dạy` và `tôi/tới` trong các
chuỗi phím bị lặp.

Trên **810 câu VSEC validation**, F1 sửa lỗi giữ ở **65,94%**, độ đúng cả câu
**50,62%**, tỷ lệ sửa nhầm **0,38%**. Trên mẫu **200 câu Wikipedia validation**
(seed 73), F1 **70,12% → 69,84%**, tỷ lệ sửa nhầm **0,63% → 0,65%**. Phần mở
rộng phục vụ lỗi gõ rất nặng, vốn hiếm trong hai tập validation này; nó chưa
chứng minh cải thiện độ chính xác chung. Các báo cáo nằm trong
`reports/noisy-telex-*.json`. Tập test cuối vẫn chưa dùng.

### Mốc 13e — Xử lý chuỗi nhiều từ gõ lỗi liên tiếp

Sau lượt sửa đầu, hệ thống xem lại các token ASCII còn lỗi gõ Telex hoặc lặp
phím. Lượt này dùng các từ lân cận đã được sửa để xếp hạng ứng viên; từ tạo
được chỉ bằng bỏ phím lặp được ưu tiên hơn ứng viên chỉ giống phần không dấu.
Chỉ áp dụng thay thế khi có độ tin cậy và khoảng cách điểm đủ lớn. Tìm kiếm
Telex gần đúng được lập chỉ mục theo phím xóa một ký tự để tránh quét toàn bộ
từ điển cho mỗi lỗi.

Ba câu thử mới cho thấy `hayyyy → hay`, `tieueu → tiêu`, `muawa → mưa`,
`ratas → rất`, `lonwsn → lớn`, `nhaa/nhaaa → nha` và `ddoass → đó` khi ngữ
cảnh hỗ trợ. Chuỗi `ddoaoo` vẫn được giữ nguyên vì thiếu tín hiệu dấu và
không có ứng viên đủ chắc chắn. Đây là cơ chế chung cho kiểu lỗi, không phải
danh sách sửa cố định theo các câu trong ảnh.

Trên cùng mẫu **200 câu VSEC validation** (seed 73), Correction F1 giữ ở
**68,92%**, độ đúng cả câu **56,0%**, tỷ lệ sửa nhầm **0,28%**. Trên mẫu
**200 câu Wikipedia validation** (seed 73), F1 giữ ở **69,84%**, độ đúng cả
câu **67,0%**, tỷ lệ sửa nhầm **0,65%**. Các báo cáo mới nằm trong
`reports/noisy-telex-iterative-*.json`. Bước này cải thiện các ví dụ gõ lỗi
nặng nhưng chưa làm tăng điểm trên hai mẫu validation; toàn bộ VSEC và tập
test cuối chưa được đánh giá lại cho phiên bản này.

### Mốc 13f — Tự sinh lỗi thường gặp và sửa theo nhóm lỗi

`scripts/auto_typo_audit.py` tạo lỗi có seed cố định từ câu sạch, đo riêng
11 nhóm: xóa/chèn/thay/đảo ký tự, đổi dấu, lặp phím, Telex, phím `w` gõ muộn,
bỏ dấu rồi lặp phím, bỏ toàn bộ dấu và gõ nhầm phím QWERTY lân cận. Bộ sinh
giữ kiểu chữ hoa của từ gốc khi chuyển sang Telex. Các trường hợp từ train
dùng để tìm lỗi của pipeline; validation được tạo riêng để đo lại, không dùng
tập test cuối. Mỗi báo cáo còn có câu sạch để đo số lần sửa nhầm.

Lần cải tiến này bổ sung ứng viên cho từ thiếu một chữ **và** mất dấu, ví dụ
`thi → thái` khi có ngữ cảnh “Hoàng … tử”. Với từ ASCII thiếu dấu mà detector
không phát hiện, hệ thống chỉ sửa khi ứng viên có lợi thế ngữ cảnh lớn và có
cặp từ hỗ trợ trong trigram train. Bước xem lại phím lặp không được ghi đè
một từ có dấu đã được ngữ cảnh chọn đúng, ví dụ `Sanggggg tác → Sáng tác`.

- Trên 88 lỗi tự sinh từ **train** (8 lỗi/nhóm): sửa đúng **80 → 82**; 16 câu
  sạch đều có 1 từ bị sửa nhầm ở cả hai bản.
- Trên 132 lỗi tự sinh từ **validation** (12 lỗi/nhóm): sửa đúng **101 → 106**.
  Bỏ dấu rồi lặp phím tăng **6/12 → 9/12**, bỏ hết dấu **5/12 → 7/12**;
  24 câu sạch vẫn có **5** từ bị sửa nhầm ở cả hai bản.
- Trên mẫu 200 câu **VSEC validation** (seed 73), Correction F1 tăng
  **68,92% → 69,06%**, độ đúng cả câu **56,0% → 56,5%**, tỷ lệ sửa nhầm
  giữ **0,28%**.
- Trên mẫu 200 câu **Wikipedia validation** (seed 73), Correction F1 tăng
  **69,84% → 70,12%**, độ đúng cả câu **67,0% → 67,5%**, tỷ lệ sửa nhầm
  giảm **0,65% → 0,63%**.

Các phép đo đều trên validation hoặc train, không phải kết quả test cuối.
Báo cáo nằm trong `reports/auto-typo-*-20261202.json`.

### Mốc 13g — Sửa thêm lỗi gõ Telex hỗn hợp

Vòng xem lại ứng viên nay dùng cả từ bên trái lẫn bên phải khi câu có nhiều lỗi
liền nhau. Với từ trộn dấu Unicode và phím Telex như `rôiff`, hệ thống so
khóa Telex của đầu vào với khóa của ứng viên để nhận ra `rồi`. Khi chuỗi bắt
đầu bằng `dd`, ứng viên phải bắt đầu bằng `đ`, tránh chọn nhầm một từ khác
như `hóa` cho `ddoass`. Việc gõ đảo hai phím liền nhau được tính là một dạng
lỗi riêng khi chấm ứng viên. Từ hiếm vẫn có thể vào vòng xét nếu không có
ứng viên tần suất cao, nhưng phải vượt qua điều kiện về điểm ngữ cảnh.

Ví dụ đã kiểm tra: `coo aasys borr tooiiii ddi maatssss rôiff` →
`cô ấy bỏ tôi đi mất rồi`; `cuoonsns sachs nayfyf ratas hayy ddoass nhaa` →
`cuốn sách này rất hay đó nha`. Những từ có nhiều cách hiểu và thiếu bằng
chứng ngữ cảnh, như `cana`, có thể vẫn được giữ nguyên để tránh sửa sai.

Trên mẫu 200 câu VSEC validation (seed 73), Correction F1 giữ **69,06%**,
độ đúng cả câu **56,5%**, tỷ lệ sửa nhầm **0,28%**. Đây là kết quả validation,
không phải test cuối; báo cáo ở `reports/typo-context-vsec-sample-20261203.json`.
Trên mẫu 200 câu Wikipedia validation cùng seed, Correction F1 giữ **70,12%**,
độ đúng cả câu **67,5%**, tỷ lệ sửa nhầm **0,63%**; báo cáo ở
`reports/typo-context-wiki-sample-20261203.json`.

Chạy lại bộ lỗi validation (cần các artifact cục bộ như phần hướng dẫn demo):

```bash
python -m scripts.auto_typo_audit \
  --source data/processed/viwiki-20261101-expanded-2000/validation.jsonl \
  --source-split validation --per-operation 12 --clean-controls 24 --seed 73 \
  --detector artifacts/viwiki-vsec-typing-augmented-detector.pt \
  --vocabulary data/processed/viwiki-20261101-expanded-2000/vocabulary.json \
  --trigram artifacts/viwiki-vsec-mixed-trigram.json \
  --output reports/auto-typo-validation-rerun.json
```

### Mốc 14 — Baseline và ablation study

Đã chạy các ablation trên validation dedup, không sử dụng test:

- Edit-distance baseline đạt Accuracy@1 56,30%.
- Context + edit đạt 65,93%, tăng 9,63 điểm phần trăm so với baseline.
- Frequency score làm giảm nhẹ kết quả nên cấu hình chính đã đặt `frequency_weight=0.0`.
- Bigram thuần tốt nhất ở ranking có vị trí lỗi biết trước, nhưng giảm chất lượng end-to-end.
- Mô hình nội suy không frequency đạt end-to-end Correction F1 47,79%.
- Đã tạo biểu đồ so sánh ablation và Accuracy@1 theo từng loại lỗi.

Chạy lại thí nghiệm:

```bash
python -m scripts.run_ablation \
  --train data/processed/viwiki-20261101-smoke-dedup/train.jsonl \
  --evaluation data/processed/viwiki-20261101-smoke-dedup/validation.jsonl \
  --output reports/viwiki-20261101-smoke-dedup-ablation.json \
  --figure reports/figures/viwiki-20261101-smoke-dedup-ranker-ablation.png \
  --error-figure reports/figures/viwiki-20261101-smoke-dedup-error-types.png
```

### Mốc 15 — Error analysis

Đã phân tích toàn bộ validation theo cả detector và kết quả sửa cuối:

- 54 lỗi được sửa đúng, 2 lỗi bị sửa thành từ sai và 17 lỗi bị detector bỏ sót.
- 62 lỗi được phát hiện nhưng giữ nguyên do chưa đủ margin.
- Detector tạo 575 false positive, nhưng cơ chế an toàn giữ nguyên 540 trường hợp.
- Chỉ 35 token đúng bị thay đổi, tương ứng false-correction rate 0,58%.
- Đã lưu ví dụ sửa đúng, sửa sai, bỏ sót, false correction và false positive an toàn.
- Đã tạo confusion matrix của BiLSTM và biểu đồ kết quả end-to-end.

Chi tiết nằm trong `reports/VIWIKI_SMOKE_DEDUP_ERROR_ANALYSIS.md`.

### Mốc 16 — Báo cáo tổng kết và tái lập validation

Đã bổ sung:

- `reports/FINAL_REPORT_DRAFT.md`: bản nháp báo cáo tiếng Việt đầy đủ.
- `reports/DECISION_LOG.md`: nhật ký các quyết định dữ liệu, mô hình và tuning.
- `scripts/reproduce_validation.py`: chạy lại detector, candidates, ranker,
  end-to-end, ablation và error analysis bằng một lệnh.
- Kiểm thử tự động bảo đảm script tái lập không tham chiếu `test.jsonl`.

Chạy lại toàn bộ báo cáo validation đã khóa:

```bash
python -m scripts.reproduce_validation \
  --data-dir data/processed/viwiki-20261101-smoke-dedup \
  --artifact-dir artifacts \
  --experiment-name viwiki-20261101-smoke-dedup \
  --device cpu
```

Thêm `--include-tuning` nếu cần tái tạo cả grid search validation. Dùng
`--dry-run` để xem toàn bộ lệnh mà không chạy. Script này không đọc tập test.

### Mốc 17 — Mở rộng corpus và huấn luyện lại

Corpus được mở rộng từ 127 lên 2.000 bài Wikipedia chính thức. Sau lọc trùng,
dữ liệu gồm 53.953 câu; validation OOV giảm từ 10,61% xuống 3,22% và vocabulary
train tăng từ 5.367 lên 40.127 token.

Kết quả validation mới:

- BiLSTM ERROR-F1: 54,13% (mốc smoke: 28,50%).
- Candidate Recall@5: 83,06%.
- Ranker Context Accuracy@1: 75,12%.
- End-to-end Correction F1: 61,21% (mốc smoke: 47,79%).
- Accuracy@3: 66,49%.
- Sentence Accuracy: 65,24%.
- False Correction Rate: 0,40%.

Grid search validation chọn detector threshold `0.50` và minimum rank margin
`1.00`. Tập test mở rộng đã được tạo nhưng chưa được đọc. Chi tiết nằm trong
`reports/VIWIKI_EXPANDED_2000_20261101.md`.

### Mốc 18 — Bổ sung ngữ cảnh VSEC train

Trigram mới đếm trên 43.312 câu Wikipedia train và 6.819 câu VSEC train sạch
(VSEC được lặp 3 lần để tăng trọng số ngữ cảnh lỗi gõ thật). Detector BiLSTM,
từ điển ứng viên và ngưỡng suy luận giữ nguyên. Không dùng validation hoặc test
để huấn luyện.

Trên **toàn bộ 810 câu VSEC validation** (938 token lỗi), Correction F1 tăng
từ **37,43% lên 39,76%**, số lỗi sửa đúng tăng từ **250 lên 264** và tỷ lệ sửa
nhầm token đúng giảm từ **0,32% xuống 0,19%**. Trên cùng mẫu 200 câu Wikipedia
validation (seed 73), F1 thay đổi từ **65,20% xuống 64,91%**. Kết quả có thể
khác trên câu tùy ý; ví dụ `đép` vẫn chưa được sửa trong một số ngữ cảnh.

Tái tạo trigram mới từ hai tập **train**:

```bash
python -m scripts.train_language_model \
  --train data/processed/viwiki-20261101-expanded-2000/train.jsonl \
  --additional-train data/processed/vsec/train.jsonl \
  --additional-weight 3 \
  --output artifacts/viwiki-vsec-mixed-trigram.json
```

Metric chi tiết nằm trong `reports/vsec-full-end-to-end-validation.json`,
`reports/vsec-mixed-trigram-full-validation.json` và
`reports/wiki-mixed-trigram-validation-sample.json`. Artifact lớn được Git bỏ
qua; thành viên khác cần chạy lệnh trên để tạo trên máy mình.

### Mốc 19 — Phân tích lỗi và cải thiện chọn ứng viên

Trên 938 lỗi của VSEC validation, từ đúng đã có trong từ điển ở 928 trường hợp,
nhưng danh sách 5 ứng viên chỉ chứa từ đúng ở 540 trường hợp. Khi mở rộng lên
20 ứng viên, số đó tăng lên 661. Sau đó thử các ngưỡng detector 0,7/0,8/0,9
trên validation; chọn **0,8** làm mặc định để cân bằng VSEC và Wikipedia.

- VSEC validation toàn bộ 810 câu: Correction F1 **39,76% → 44,74%**;
  sửa đúng **264 → 306** lỗi; false-correction rate **0,19% → 0,25%**.
- Wikipedia validation mẫu 200 câu, seed 73: Correction F1
  **64,91% → 67,54%**.
- Ngưỡng 0,7 đạt VSEC F1 **48,92%**, nhưng Wikipedia mẫu giảm còn **65,82%**
  và sửa nhầm tăng, nên chỉ lưu như cấu hình thí nghiệm.
- Bộ xếp hạng pairwise học từ VSEC train và detector ký tự đã được thử;
  cả hai chưa cải thiện đủ ổn định để đưa vào demo.

Các phép đo, giới hạn và lệnh tái tạo nằm trong
`reports/VSEC_CANDIDATE_AND_THRESHOLD_20261128.md`. Tập test vẫn chưa dùng.

