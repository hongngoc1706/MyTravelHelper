"""
MyTravelHelper - Trợ lý du lịch ảo dùng mô hình Hugging Face chạy cục bộ.

Chạy:  streamlit run app.py
"""
from __future__ import annotations

import html
import io

import pandas as pd
import streamlit as st

import travel_nlp as nlp

st.set_page_config(page_title="MyTravelHelper", page_icon="🧳", layout="wide")


# ---------------------------------------------------------------------------
# Nạp mô hình MỘT lần cho toàn bộ phiên / người dùng (st.cache_resource)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Đang nạp mô hình phân tích cảm xúc...")
def get_sentiment():
    return nlp.load_sentiment()


@st.cache_resource(show_spinner="Đang nạp mô hình Zero-Shot (mDeBERTa)...")
def get_zero_shot():
    return nlp.load_zero_shot()


@st.cache_resource(show_spinner="Đang nạp mô hình nhận dạng thực thể (NER)...")
def get_ner():
    return nlp.load_ner()


SAMPLE_REVIEWS = [
    "Khách sạn sạch sẽ, nhân viên thân thiện nhưng giá hơi đắt. Đồ ăn sáng ngon.",
    "Chuyến đi quá tệ, xe đón trễ 2 tiếng và phòng thì bẩn.",
    "Tour bình thường, không có gì đặc biệt.",
    "Biển Nha Trang rất đẹp, hải sản tươi ngon, giá cả hợp lý.",
    "The room was spacious but breakfast was terrible.",
]
SAMPLE_REQUESTS = [
    "Tìm giúp tôi khách sạn ở Đà Lạt cho 2 người cuối tuần này",
    "Tôi muốn đặt tour Hạ Long 3 ngày 2 đêm vào ngày 15/12, ngân sách 5 triệu",
    "Làm sao để đi từ sân bay Tân Sơn Nhất đến chợ Bến Thành?",
    "Đặt vé máy bay đi Phú Quốc sáng mai",
    "Thời tiết ở Sa Pa tháng 1 thế nào?",
    "Quán phở nào ngon ở Hà Nội?",
]
SENTI_ICON = {"Tích cực": "😊", "Trung lập": "😐", "Tiêu cực": "😞", "Trung lập / lẫn lộn": "😐"}
SENTI_COLOR = {"Tích cực": "#1a7f37", "Trung lập": "#6e7781", "Tiêu cực": "#cf222e",
               "Trung lập / lẫn lộn": "#9a6700"}
ENT_COLOR = {"Địa điểm": "#ddf4ff", "Thời gian": "#fff8c5", "Tổ chức": "#fbefff",
             "Người": "#ffebe9", "Thời lượng": "#dafbe1", "Số người / phòng": "#ffeff7",
             "Ngân sách": "#fff1e5"}


def highlight_entities(text: str, ents) -> str:
    """Tô màu thực thể trong câu (HTML)."""
    out, pos = [], 0
    for e in ents:
        out.append(html.escape(text[pos:e["start"]]))
        color = ENT_COLOR.get(e["type"], "#eee")
        out.append(f'<mark style="background:{color};padding:2px 6px;border-radius:6px;color:#111">'
                   f'{html.escape(text[e["start"]:e["end"]])} '
                   f'<small style="opacity:.7"><b>{e["type"]}</b></small></mark>')
        pos = e["end"]
    out.append(html.escape(text[pos:]))
    return '<div style="font-size:1.15rem;line-height:2.2">' + "".join(out) + "</div>"


def badge(label: str) -> str:
    c = SENTI_COLOR.get(label, "#555")
    return (f'<span style="background:{c};color:white;padding:3px 10px;border-radius:12px">'
            f'{SENTI_ICON.get(label, "")} {label}</span>')


# ---------------------------------------------------------------------------
# Thanh bên
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🧳 MyTravelHelper")
    st.caption("Trợ lý du lịch ảo – mô hình Hugging Face miễn phí chạy cục bộ trên CPU")
    topic_thr = st.slider("Ngưỡng chủ đề / khía cạnh (mỗi mệnh đề)", 0.3, 0.95, 0.8, 0.05,
                          help="Zero-shot multi-label: chủ đề có điểm ≥ ngưỡng mới được giữ")
    st.markdown("**Mô hình sử dụng**")
    st.markdown(
        f"- Cảm xúc: `{nlp.SENTIMENT_MODEL}`\n"
        f"- Zero-shot: `{nlp.ZERO_SHOT_MODEL}`\n"
        f"- NER: `{nlp.NER_MODEL}`"
    )
    if nlp.low_memory_mode():
        st.info("Chế độ tiết kiệm RAM đang bật (trọng số bfloat16).")

st.title("🧳 MyTravelHelper – Trợ lý du lịch thông minh")

tab_review, tab_request, tab_batch, tab_about = st.tabs(
    ["📝 Phân tích đánh giá", "💬 Phân tích yêu cầu", "📊 Phân tích hàng loạt (CSV)", "ℹ️ Giới thiệu"])

# ---------------------------------------------------------------------------
# Tab 1: Đánh giá chuyến đi -> cảm xúc, chủ đề, cảm xúc theo khía cạnh
# ---------------------------------------------------------------------------
with tab_review:
    st.subheader("Phân tích đánh giá chuyến đi")
    sample = st.selectbox("Chọn đánh giá mẫu (hoặc tự nhập bên dưới)", ["(tự nhập)"] + SAMPLE_REVIEWS)
    review = st.text_area("Đánh giá của bạn", value="" if sample == "(tự nhập)" else sample,
                          height=110, placeholder="VD: Phòng rộng, view đẹp nhưng đồ ăn hơi mặn...")
    if st.button("Phân tích đánh giá", type="primary", disabled=not review.strip()):
        sent_pipe, zs_pipe = get_sentiment(), get_zero_shot()
        with st.spinner("Đang phân tích..."):
            res = nlp.analyze_review(review, threshold=topic_thr,
                                     zs_pipe=zs_pipe, sent_pipe=sent_pipe)
            all_topics = nlp.topic_scores(review, pipe=zs_pipe)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### 1. Cảm xúc tổng thể")
            s = res["sentiment"]
            st.markdown(badge(s["label_vi"]) + f" &nbsp; độ tin cậy **{s['score']:.0%}**",
                        unsafe_allow_html=True)
            st.bar_chart(pd.Series(s["scores"], name="Xác suất"), horizontal=True, height=180)
        with c2:
            st.markdown("#### 2. Chủ đề được nhắc đến")
            if res["topics"]:
                st.markdown(" ".join(f"`{t['topic']}`" for t in res["topics"]))
            else:
                st.write("Không phát hiện chủ đề nào vượt ngưỡng.")
            st.caption("Điểm zero-shot trên toàn đoạn (tham khảo):")
            st.bar_chart(pd.Series(all_topics, name="Điểm"), horizontal=True, height=220)

        st.markdown("#### 3. Cảm xúc theo khía cạnh (Aspect-based)")
        summary = res["aspects"]["summary"]
        if summary:
            cols = st.columns(min(len(summary), 4))
            for i, (asp, lab) in enumerate(summary.items()):
                cols[i % len(cols)].markdown(f"**{asp}**<br>{badge(lab)}", unsafe_allow_html=True)
        df = pd.DataFrame(res["aspects"]["details"])
        df["topics"] = df["topics"].apply(lambda x: ", ".join(x) if x else "—")
        df.columns = ["Mệnh đề", "Khía cạnh", "Cảm xúc", "Độ tin cậy"]
        st.dataframe(df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Tab 2: Yêu cầu người dùng -> ý định + thực thể
# ---------------------------------------------------------------------------
with tab_request:
    st.subheader("Phân loại ý định & trích xuất thực thể")
    sample_q = st.selectbox("Chọn yêu cầu mẫu", ["(tự nhập)"] + SAMPLE_REQUESTS)
    request = st.text_input("Yêu cầu của bạn", value="" if sample_q == "(tự nhập)" else sample_q,
                            placeholder="VD: Đặt giúp tôi tour Đà Nẵng 3 ngày 2 đêm cho 4 người")
    if st.button("Phân tích yêu cầu", type="primary", disabled=not request.strip()):
        zs_pipe, ner_pipe = get_zero_shot(), get_ner()
        with st.spinner("Đang phân tích..."):
            res = nlp.analyze_request(request, zs_pipe=zs_pipe, ner_pipe=ner_pipe)
        intent = res["intent"]
        st.markdown(f"#### Ý định: **{intent['intent']}** ({intent['score']:.0%})")
        rk = pd.DataFrame(intent["ranking"])
        st.bar_chart(rk.set_index("intent")["score"].sort_values(), horizontal=True, height=230)
        with st.expander("Chi tiết điểm (zero-shot + từ khoá)"):
            rk["keywords"] = rk["keywords"].apply(lambda x: ", ".join(x) if x else "—")
            rk.columns = ["Ý định", "Điểm cuối", "Điểm zero-shot", "Từ khoá khớp"]
            st.dataframe(rk, use_container_width=True, hide_index=True)

        st.markdown("#### Thực thể")
        ents = res["entities"]
        st.markdown(highlight_entities(request, ents), unsafe_allow_html=True)
        if ents:
            st.dataframe(pd.DataFrame([{"Thực thể": e["text"], "Loại": e["type"],
                                        "Nguồn": "mô hình NER" if e["source"] == "model" else "quy tắc (regex)",
                                        "Độ tin cậy": round(e["score"], 3)} for e in ents]),
                         use_container_width=True, hide_index=True)
        else:
            st.write("Không tìm thấy thực thể nào.")

# ---------------------------------------------------------------------------
# Tab 3 (mở rộng): phân tích hàng loạt từ file CSV
# ---------------------------------------------------------------------------
with tab_batch:
    st.subheader("Phân tích hàng loạt nhiều đánh giá")
    st.write("Tải lên file CSV có cột **review** (hoặc dùng dữ liệu mẫu).")
    up = st.file_uploader("File CSV", type="csv")
    use_sample = st.checkbox("Dùng dữ liệu mẫu data/sample_reviews.csv", value=up is None)
    if st.button("Phân tích hàng loạt", type="primary"):
        try:
            data = pd.read_csv(up) if (up is not None and not use_sample) else pd.read_csv("data/sample_reviews.csv")
        except Exception as ex:  # noqa: BLE001
            st.error(f"Không đọc được file: {ex}")
            st.stop()
        if "review" not in data.columns:
            st.error("File CSV phải có cột 'review'.")
            st.stop()
        data = data.dropna(subset=["review"]).head(100)
        sent_pipe, zs_pipe = get_sentiment(), get_zero_shot()
        rows, bar = [], st.progress(0.0, text="Đang phân tích...")
        for i, r in enumerate(data["review"].astype(str)):
            s = nlp.analyze_sentiment(r, pipe=sent_pipe)
            t = nlp.aspect_sentiment(r, threshold=topic_thr, zs_pipe=zs_pipe, sent_pipe=sent_pipe)["topics"]
            rows.append({"Đánh giá": r, "Cảm xúc": s["label_vi"], "Độ tin cậy": round(s["score"], 3),
                         "Chủ đề": ", ".join(x["topic"] for x in t)})
            bar.progress((i + 1) / len(data), text=f"Đã phân tích {i + 1}/{len(data)}")
        out = pd.DataFrame(rows)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Phân bố cảm xúc**")
            st.bar_chart(out["Cảm xúc"].value_counts())
        with c2:
            st.markdown("**Số lần mỗi chủ đề được nhắc đến**")
            topics = out["Chủ đề"].str.split(", ").explode()
            st.bar_chart(topics[topics != ""].value_counts())
        st.dataframe(out, use_container_width=True, hide_index=True)
        buf = io.StringIO()
        out.to_csv(buf, index=False)
        st.download_button("Tải kết quả (CSV)", buf.getvalue().encode("utf-8-sig"),
                           "ket_qua_phan_tich.csv", "text/csv")

# ---------------------------------------------------------------------------
# Tab 4: Giới thiệu
# ---------------------------------------------------------------------------
with tab_about:
    st.markdown("""
### Kiến trúc xử lý
```
Đánh giá ─┬─► [Text Classification: XLM-RoBERTa sentiment] ─► Tích cực / Trung lập / Tiêu cực
          ├─► [Zero-Shot: mDeBERTa, multi_label]          ─► Chủ đề (ẩm thực, chỗ ở, giá cả, ...)
          └─► Tách mệnh đề ─► (Zero-Shot + Sentiment) từng mệnh đề ─► Cảm xúc theo khía cạnh

Yêu cầu  ─┬─► [Zero-Shot: mDeBERTa] + từ khoá ─► Ý định (tìm khách sạn, đặt tour, hỏi đường, ...)
          └─► [Token Classification: DistilBERT NER] + regex ─► Thực thể (địa điểm, thời gian, ...)
```
Tất cả mô hình đều miễn phí, được tải về `~/.cache/huggingface` ở lần chạy đầu và chạy trên CPU.
Không cần Access Token, không dùng dịch vụ trả phí.
""")
