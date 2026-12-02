"""
travel_nlp.py - Module xử lý ngôn ngữ tự nhiên cho MyTravelHelper.

Toàn bộ mô hình đều là mô hình MIỄN PHÍ trên Hugging Face Hub, chạy CỤC BỘ
trên CPU bằng hàm `pipeline` của thư viện transformers (không cần Access Token,
không gọi Inference Providers).

Các mô hình sử dụng (đều hỗ trợ đa ngôn ngữ, có tiếng Việt):
  1. Sentiment (Text Classification):
       cardiffnlp/twitter-xlm-roberta-base-sentiment
  2. Zero-Shot Classification (ý định, chủ đề, khía cạnh):
       MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
  3. Token Classification / NER (địa điểm, tổ chức, người, ngày tháng):
       Davlan/distilbert-base-multilingual-cased-ner-hrl

Module này KHÔNG phụ thuộc Streamlit nên có thể import từ notebook lẫn app.py.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Dict, List

# ---------------------------------------------------------------------------
# 1. Cấu hình mô hình
# ---------------------------------------------------------------------------
SENTIMENT_MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
ZERO_SHOT_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
NER_MODEL = "Davlan/distilbert-base-multilingual-cased-ner-hrl"

# Nhãn cảm xúc: nhãn gốc của mô hình -> nhãn tiếng Việt
SENTIMENT_LABELS_VI = {
    "positive": "Tích cực",
    "neutral": "Trung lập",
    "negative": "Tiêu cực",
}

# Chủ đề/khía cạnh của một đánh giá du lịch.
# Khoá = tên hiển thị tiếng Việt; giá trị = nhãn đưa vào mô hình zero-shot.
# (mDeBERTa được huấn luyện NLI đa ngôn ngữ nên văn bản tiếng Việt có thể
#  so khớp với nhãn tiếng Anh -> nhãn tiếng Anh cho kết quả ổn định hơn.)
TOPIC_LABELS = {
    "Ẩm thực": "food and drinks",
    "Chỗ ở / phòng": "hotel room and accommodation",
    "Giá cả": "price and cost",
    "Di chuyển": "transportation and travel",
    "Dịch vụ / nhân viên": "service and staff",
    "Cảnh quan / địa điểm": "scenery and sightseeing",
}

# Với ý định, thử nghiệm (xem notebook) cho thấy nhãn tiếng Việt ngắn gọn
# + giả thuyết tiếng Việt cho độ chính xác cao nhất.
INTENT_LABELS = {
    "Tìm khách sạn / chỗ ở": "tìm khách sạn",
    "Đặt tour du lịch": "đặt tour du lịch",
    "Hỏi đường / chỉ đường": "hỏi đường",
    "Tìm nhà hàng / quán ăn": "tìm quán ăn",
    "Đặt vé di chuyển": "đặt vé máy bay, tàu hoặc xe",
    "Hỏi thời tiết": "hỏi thời tiết",
}

# Từ khoá gợi ý cho từng ý định (kết hợp với zero-shot để tăng độ chính xác)
INTENT_KEYWORDS = {
    "Tìm khách sạn / chỗ ở": ["khách sạn", "homestay", "resort", "nhà nghỉ", "đặt phòng",
                              "chỗ ở", "chỗ nghỉ", "hotel", "hostel", "room"],
    "Đặt tour du lịch": ["tour", "tham quan", "trọn gói", "lịch trình"],
    "Hỏi đường / chỉ đường": ["chỉ đường", "đường đi", "đường nào", "làm sao để đi", "đi như thế nào",
                              "bao xa", "how do i get", "direction", "đi tới", "đi đến"],
    "Tìm nhà hàng / quán ăn": ["quán", "nhà hàng", "món", "ăn", "đặc sản", "cà phê", "cafe",
                               "restaurant", "food", "eat"],
    "Đặt vé di chuyển": ["vé", "máy bay", "chuyến bay", "tàu hỏa", "vé tàu", "xe khách",
                         "ticket", "flight"],
    "Hỏi thời tiết": ["thời tiết", "mưa", "nắng", "nhiệt độ", "lạnh không", "nóng không",
                      "weather", "rain"],
}
KEYWORD_BONUS = 1.0  # từ khoá là tín hiệu mạnh; zero-shot quyết định khi không có/nhiều từ khoá

TOPIC_HYPOTHESIS = "This review is about {}."
INTENT_HYPOTHESIS = "Người dùng muốn {}."


# ---------------------------------------------------------------------------
# 2. Nạp mô hình (cache trong bộ nhớ: mỗi mô hình chỉ nạp một lần)
#    Lần chạy đầu, pipeline sẽ tải mô hình về ~/.cache/huggingface/hub
# ---------------------------------------------------------------------------
def low_memory_mode() -> bool:
    """Chế độ tiết kiệm RAM (nạp trọng số bfloat16), bật bằng biến môi trường
    MTH_LOW_MEMORY=1. Đo thực tế: cả 3 mô hình ở float32 dùng ~1.6 GB RAM,
    vẫn dưới giới hạn ~2.7 GB của Streamlit Community Cloud nên mặc định TẮT.
    """
    return os.environ.get("MTH_LOW_MEMORY") == "1"


def _pipeline(task: str, model: str, **kwargs):
    from transformers import pipeline
    if low_memory_mode():
        import torch
        kwargs["dtype"] = torch.bfloat16
    return pipeline(task, model=model, device=-1, **kwargs)  # device=-1: chạy trên CPU


@lru_cache(maxsize=None)
def load_sentiment():
    return _pipeline("text-classification", SENTIMENT_MODEL)


@lru_cache(maxsize=None)
def load_zero_shot():
    return _pipeline("zero-shot-classification", ZERO_SHOT_MODEL)


@lru_cache(maxsize=None)
def load_ner():
    return _pipeline("token-classification", NER_MODEL, aggregation_strategy="simple")


# ---------------------------------------------------------------------------
# 3. Phân tích cảm xúc
# ---------------------------------------------------------------------------
def analyze_sentiment(text: str, pipe=None) -> Dict:
    """Trả về nhãn cảm xúc (Tích cực/Trung lập/Tiêu cực) và điểm của cả 3 nhãn."""
    pipe = pipe or load_sentiment()
    scores = pipe(text, top_k=None, truncation=True, max_length=512)
    scores = {s["label"]: float(s["score"]) for s in scores}
    best = max(scores, key=scores.get)
    return {
        "label": best,
        "label_vi": SENTIMENT_LABELS_VI.get(best, best),
        "score": scores[best],
        "scores": {SENTIMENT_LABELS_VI.get(k, k): v for k, v in scores.items()},
    }


# ---------------------------------------------------------------------------
# 4. Tách câu / mệnh đề (phục vụ phân tích theo khía cạnh)
# ---------------------------------------------------------------------------
_CLAUSE_SPLIT = re.compile(
    r"(?<=[.!?;])\s+|\n+|,\s*|\s+(?:nhưng|tuy nhiên|song|còn|và|but|however|whereas|and)\s+",
    flags=re.IGNORECASE,
)


def split_clauses(text: str, min_words: int = 3) -> List[str]:
    """Tách đánh giá thành các câu/mệnh đề; gộp mệnh đề quá ngắn vào mệnh đề trước."""
    parts = [p.strip(" ,.;!?") for p in _CLAUSE_SPLIT.split(text) if p and p.strip(" ,.;!?")]
    clauses: List[str] = []
    for p in parts:
        if clauses and len(p.split()) < min_words:
            clauses[-1] = clauses[-1] + ", " + p
        else:
            clauses.append(p)
    return clauses or [text.strip()]


# ---------------------------------------------------------------------------
# 5. Phát hiện chủ đề (Zero-Shot, đa nhãn)
# ---------------------------------------------------------------------------
def detect_topics(text: str, threshold: float = 0.5, pipe=None) -> List[Dict]:
    """Trả về danh sách chủ đề có điểm >= threshold (multi-label), sắp xếp giảm dần."""
    pipe = pipe or load_zero_shot()
    labels_en = list(TOPIC_LABELS.values())
    en2vi = {v: k for k, v in TOPIC_LABELS.items()}
    out = pipe(text, candidate_labels=labels_en, multi_label=True,
               hypothesis_template=TOPIC_HYPOTHESIS)
    res = [{"topic": en2vi[l], "score": float(s)} for l, s in zip(out["labels"], out["scores"])]
    return [r for r in res if r["score"] >= threshold]


def topic_scores(text: str, pipe=None) -> Dict[str, float]:
    """Điểm của tất cả chủ đề (dùng để vẽ biểu đồ)."""
    pipe = pipe or load_zero_shot()
    en2vi = {v: k for k, v in TOPIC_LABELS.items()}
    out = pipe(text, candidate_labels=list(TOPIC_LABELS.values()), multi_label=True,
               hypothesis_template=TOPIC_HYPOTHESIS)
    return {en2vi[l]: float(s) for l, s in zip(out["labels"], out["scores"])}


# ---------------------------------------------------------------------------
# 6. Phân tích cảm xúc theo khía cạnh (Aspect-Based Sentiment Analysis)
#    Ý tưởng: tách mệnh đề -> mỗi mệnh đề: zero-shot tìm khía cạnh,
#    sentiment model tính cảm xúc -> gộp kết quả theo khía cạnh.
# ---------------------------------------------------------------------------
def aspect_sentiment(text: str, threshold: float = 0.8,
                     zs_pipe=None, sent_pipe=None) -> Dict:
    zs_pipe = zs_pipe or load_zero_shot()
    sent_pipe = sent_pipe or load_sentiment()
    details = []
    topic_max: Dict[str, float] = {}
    for clause in split_clauses(text):
        scores = topic_scores(clause, pipe=zs_pipe)
        topics = [(k, v) for k, v in scores.items() if v >= threshold]
        if not topics:  # gán chủ đề có điểm cao nhất nếu đủ "gần"
            best = max(scores.items(), key=lambda kv: kv[1])
            topics = [best] if best[1] >= 0.3 else []
        for k, v in topics:
            topic_max[k] = max(topic_max.get(k, 0.0), v)
        senti = analyze_sentiment(clause, pipe=sent_pipe)
        details.append({
            "clause": clause,
            "topics": [k for k, _ in topics],
            "sentiment": senti["label_vi"],
            "sentiment_score": round(senti["score"], 3),
        })

    # Gộp theo khía cạnh: điểm = trung bình (+1 tích cực, 0 trung lập, -1 tiêu cực)
    polarity = {"Tích cực": 1, "Trung lập": 0, "Tiêu cực": -1}
    agg: Dict[str, List[int]] = {}
    for d in details:
        for t in d["topics"]:
            agg.setdefault(t, []).append(polarity[d["sentiment"]])
    summary = {}
    for t, vals in agg.items():
        avg = sum(vals) / len(vals)
        summary[t] = "Tích cực" if avg > 0.3 else ("Tiêu cực" if avg < -0.3 else "Trung lập / lẫn lộn")
    topics = [{"topic": k, "score": v} for k, v in
              sorted(topic_max.items(), key=lambda kv: kv[1], reverse=True)]
    return {"details": details, "summary": summary, "topics": topics}


# ---------------------------------------------------------------------------
# 7. Phân loại ý định (Zero-Shot, đơn nhãn)
# ---------------------------------------------------------------------------
def classify_intent(text: str, pipe=None) -> Dict:
    pipe = pipe or load_zero_shot()
    en2vi = {v: k for k, v in INTENT_LABELS.items()}
    out = pipe(text, candidate_labels=list(INTENT_LABELS.values()),
               hypothesis_template=INTENT_HYPOTHESIS)
    zs = {en2vi[l]: float(s) for l, s in zip(out["labels"], out["scores"])}
    # Kết hợp: điểm zero-shot + thưởng nếu câu chứa từ khoá của ý định, rồi chuẩn hoá lại
    low = text.lower()
    matched = {k: [w for w in kws if re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", low)]
               for k, kws in INTENT_KEYWORDS.items()}
    combined = {k: zs[k] + (KEYWORD_BONUS if matched[k] else 0.0) for k in zs}
    total = sum(combined.values())
    ranking = sorted(({"intent": k, "score": v / total, "zero_shot": zs[k],
                       "keywords": matched[k]} for k, v in combined.items()),
                     key=lambda r: r["score"], reverse=True)
    return {"intent": ranking[0]["intent"], "score": ranking[0]["score"], "ranking": ranking}


# ---------------------------------------------------------------------------
# 8. Trích xuất thực thể: NER (mô hình) + biểu thức chính quy (thời gian, ...)
# ---------------------------------------------------------------------------
_PLACE_WORDS = ["hồ", "chợ", "biển", "bãi biển", "núi", "phố", "đảo", "chùa", "đền", "sân bay",
                "ga", "bến xe", "thành phố", "tỉnh", "vịnh", "cầu", "bảo tàng", "lake", "beach"]

NER_TYPES_VI = {"LOC": "Địa điểm", "ORG": "Tổ chức", "PER": "Người", "DATE": "Thời gian"}

_TIME_PATTERNS = [
    r"\b(?:sáng|trưa|chiều|tối|đêm)?\s*(?:hôm nay|ngày mai|ngày kia|mai|nay)\b",
    r"\b(?:cuối tuần|tuần|tháng|năm)\s+(?:này|sau|tới)\b",
    r"\bcuối tuần\b",
    r"\b(?:thứ\s+(?:hai|ba|tư|năm|sáu|bảy|[2-7])|chủ nhật)(?:\s+(?:này|tuần sau|tới))?",
    r"\bngày\s+\d{1,2}(?:\s*(?:tháng\s*|/)\s*\d{1,2})?(?:\s*(?:năm\s*|/)\s*\d{4})?",
    r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b",
    r"\b(?:lúc\s+)?\d{1,2}\s*(?:giờ|h)(?:\s*\d{1,2}\s*(?:phút)?)?(?:\s+(?:sáng|trưa|chiều|tối))?",
    r"\btháng\s+\d{1,2}\b",
    r"\b(?:today|tonight|tomorrow|this weekend|next (?:week|month|year)|\d{1,2}\s*(?:am|pm))\b",
]
_REGEX_ENTITIES = {
    "Thời gian": _TIME_PATTERNS,
    "Thời lượng": [r"\b\d+\s*ngày(?:\s*\d+\s*đêm)?\b", r"\b\d+\s*đêm\b", r"\b\d+\s*(?:days?|nights?)\b"],
    "Số người / phòng": [r"\b\d+\s*(?:người lớn|người|khách|trẻ em|phòng|people|persons?|rooms?)\b"],
    "Ngân sách": [r"\b\d+(?:[.,]\d+)?\s*(?:triệu|tr|nghìn|ngàn|k|đồng|vnđ|vnd|usd|\$)(?=\W|$)"],
}


def _regex_entities(text: str) -> List[Dict]:
    found = []
    for etype, patterns in _REGEX_ENTITIES.items():
        for pat in patterns:
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                span = m.group(0).strip()
                if span:
                    found.append({"text": span, "type": etype, "start": m.start(),
                                  "end": m.end(), "score": 1.0, "source": "regex"})
    # loại các span bị span dài hơn bao trùm
    found.sort(key=lambda e: (e["start"], -(e["end"] - e["start"])))
    result = []
    for e in found:
        if result and e["start"] < result[-1]["end"]:
            continue
        result.append(e)
    return result


def extract_entities(text: str, min_score: float = 0.5, pipe=None) -> List[Dict]:
    pipe = pipe or load_ner()
    ents = []
    for e in pipe(text):
        if e["score"] < min_score:
            continue
        word = text[e["start"]:e["end"]].strip()
        if len(word) < 2:
            continue
        ents.append({"text": word, "type": NER_TYPES_VI.get(e["entity_group"], e["entity_group"]),
                     "start": e["start"], "end": e["end"],
                     "score": float(e["score"]), "source": "model"})
    # gộp các thực thể cùng loại nằm sát nhau (VD: "Đà" + "Lạt")
    merged: List[Dict] = []
    for e in ents:
        if merged and merged[-1]["type"] == e["type"] and e["start"] - merged[-1]["end"] <= 1:
            m = merged[-1]
            m["end"] = e["end"]
            m["text"] = text[m["start"]:m["end"]]
            m["score"] = min(m["score"], e["score"])
        else:
            merged.append(dict(e))
    # mở rộng tên riêng bị cắt (VD: mô hình chỉ nhận "Phú" trong "Phú Quốc"):
    # nối thêm các từ viết hoa liền sau
    for m in merged:
        if m["type"] in ("Địa điểm", "Tổ chức", "Người"):
            # nối phần còn lại của một từ bị cắt giữa chừng (subword)
            tail = re.match(r"\w+", text[m["end"]:])
            if tail:
                m["end"] += tail.end()
            # nối các từ viết hoa liền sau
            while True:
                nxt = re.match(r"\s+(\w+)", text[m["end"]:])
                if not nxt or not nxt.group(1)[0].isupper():
                    break
                m["end"] += nxt.end()
            m["text"] = text[m["start"]:m["end"]]
            # tên riêng đứng sau từ chỉ nơi chốn (hồ, chợ, biển, ...) -> Địa điểm
            before = text[:m["start"]].lower()
            if m["type"] != "Địa điểm" and (
                    re.search(r"(?:^|\s)(?:" + "|".join(_PLACE_WORDS) + r")\s*$", before)
                    or m["text"].split()[0].lower() in _PLACE_WORDS):
                m["type"] = "Địa điểm"
    # bổ sung thực thể từ regex nếu không chồng lấn với thực thể của mô hình
    for r in _regex_entities(text):
        if not any(r["start"] < m["end"] and m["start"] < r["end"] for m in merged):
            merged.append(r)
    return sorted(merged, key=lambda e: e["start"])


def analyze_request(text: str, zs_pipe=None, ner_pipe=None) -> Dict:
    """Phân tích yêu cầu người dùng: ý định + thực thể."""
    return {"intent": classify_intent(text, pipe=zs_pipe),
            "entities": extract_entities(text, pipe=ner_pipe)}


def analyze_review(text: str, threshold: float = 0.8,
                   zs_pipe=None, sent_pipe=None) -> Dict:
    """Phân tích đánh giá: cảm xúc tổng thể + chủ đề + cảm xúc theo khía cạnh.

    Chủ đề được lấy theo TỪNG MỆNH ĐỀ (hợp các chủ đề của mọi mệnh đề) vì thử
    nghiệm cho thấy chạy zero-shot trên cả đoạn dài dễ gán dư chủ đề.
    """
    aspects = aspect_sentiment(text, threshold=threshold, zs_pipe=zs_pipe, sent_pipe=sent_pipe)
    return {"sentiment": analyze_sentiment(text, pipe=sent_pipe),
            "topics": aspects["topics"],
            "aspects": aspects}
