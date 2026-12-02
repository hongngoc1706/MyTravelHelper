# MyTravelHelper – Trợ lý du lịch ảo

Ứng dụng Streamlit phân tích văn bản du lịch bằng các mô hình Hugging Face **miễn phí chạy cục bộ trên CPU**.

**Bản chạy trực tuyến:** https://mytravel-assistant-ngoc.streamlit.app

| Chức năng | Mô hình |
|-----------|---------|
| Cảm xúc đánh giá (tích cực / trung lập / tiêu cực) | `cardiffnlp/twitter-xlm-roberta-base-sentiment` |
| Chủ đề, cảm xúc theo khía cạnh, ý định (Zero-Shot) | `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` |
| Thực thể: địa điểm, thời gian, … (NER + regex) | `Davlan/distilbert-base-multilingual-cased-ner-hrl` |

## Chạy

```bash
pip install -r requirements.txt
streamlit run app.py
```

Lần chạy đầu, các mô hình được tải về `~/.cache/huggingface` (khoảng 3 GB). Không cần Access Token.

## Cấu trúc

- `app.py` – giao diện Streamlit (4 tab: đánh giá, yêu cầu, hàng loạt CSV, giới thiệu)
- `travel_nlp.py` – module xử lý NLP (dùng chung cho app và notebook)
- `MyTravelHelper.ipynb` – notebook trình bày quá trình xây dựng, kiểm thử
- `data/sample_reviews.csv` – dữ liệu mẫu; `images/` – ảnh chụp màn hình dùng trong notebook

Tuỳ chọn: đặt biến môi trường `MTH_LOW_MEMORY=1` để nạp trọng số bfloat16 (tiết kiệm RAM).
