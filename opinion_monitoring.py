# -*- coding: utf-8 -*-
"""
Telegram Opinion Monitoring — социальный мониторинг мнений.

Сбор постов и комментариев из Telegram → NLP-обработка (очистка, лемматизация,
сентимент, темы) → визуализации, частотные сводки и авто-отчёт (PPTX).

Демо-кейс: реакция на новый дизайн банкноты 500 ₽.

Запуск:
    pip install -r requirements.txt
    python -c "import nltk; nltk.download('stopwords')"
    # заполнить .env (TELEGRAM_API_ID, TELEGRAM_API_HASH)
    python opinion_monitoring.py
"""

import os
import re
import asyncio
from collections import Counter
from datetime import datetime, timedelta

import pandas as pd
from dotenv import load_dotenv

# ----------------------------------------------------------------------------
# 1. Конфигурация
# ----------------------------------------------------------------------------
load_dotenv()
TELEGRAM_API_ID = os.environ.get("TELEGRAM_API_ID", "")
TELEGRAM_API_HASH = os.environ.get("TELEGRAM_API_HASH", "")

PROJECT_NAME = "Новый дизайн купюры 500 ₽ — мониторинг мнений (Telegram)"
DATE_FROM = (datetime.utcnow() - timedelta(days=30)).strftime("%Y-%m-%d")
DATE_TO = datetime.utcnow().strftime("%Y-%m-%d")

KEYWORDS = [
    "500 руб", "500руб", "500 рублей", "пятисотка", "банкнота 500", "купюра 500",
    "дизайн банкноты", "редизайн купюры", "новый дизайн 500",
    "ЦБ РФ", "Центробанк", "Банк России", "банкнота", "купюра", "пятьсот",
]

TG_CHANNELS = ["centralbank_russia", "readovkanews", "davankov", "breakingmash", "readovchat"]
TG_LIMIT_PER_CHANNEL = 1500
COMMENT_LIMIT_PER_POST = 500
SESSION_NAME = "monitoring_session"

OUT_DIR = "outputs_tg"
os.makedirs(OUT_DIR, exist_ok=True)


# ----------------------------------------------------------------------------
# 2. Текстовые утилиты (очистка, лемматизация)
# ----------------------------------------------------------------------------
_morph = None
_ru_stop = None


def _init_nlp():
    """Ленивая инициализация морфологии и стоп-слов (тяжёлые импорты)."""
    global _morph, _ru_stop
    if _morph is not None:
        return
    import pymorphy3
    from nltk.corpus import stopwords
    _morph = pymorphy3.MorphAnalyzer()
    _ru_stop = set(stopwords.words("russian")) | {
        "это", "такой", "который", "ещё", "свой", "наш", "ваш", "—", "…",
    }


def clean_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"[@#][\w_]+", " ", s)
    s = re.sub(r"[^\w\sа-яА-ЯёЁ]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()


def lemmatize(s: str) -> str:
    _init_nlp()
    from razdel import tokenize
    toks = [t.text for t in tokenize(s)]
    lemmas = []
    for t in toks:
        if t in _ru_stop or t.isdigit():
            continue
        lemmas.append(_morph.parse(t)[0].normal_form)
    return " ".join(t for t in lemmas if t and t not in _ru_stop)


# ----------------------------------------------------------------------------
# 3. Сбор сообщений из Telegram (посты + комментарии)
# ----------------------------------------------------------------------------
def contains_keywords(text: str, keywords) -> bool:
    if not keywords:
        return True
    t = (text or "").lower()
    return any(k.lower() in t for k in keywords)


async def fetch_tg_with_comments(channels, limit=1000, date_from=None, date_to=None,
                                 keywords=None, comment_limit_per_post=500,
                                 session_name=SESSION_NAME):
    """
    Собирает посты из каналов и комментарии из привязанных чатов обсуждений.
    Возвращает DataFrame: 'datatype' ∈ {'post','comment'}, 'parent_post_id' связывает
    комментарий с постом.
    """
    from telethon import TelegramClient
    try:
        from telethon.tl.functions.channels import GetFullChannel
    except ImportError:
        from telethon.tl.functions.channels import GetFullChannelRequest as GetFullChannel
    try:
        from telethon.tl.functions.messages import GetDiscussionMessage
    except ImportError:
        from telethon.tl.functions.messages import GetDiscussionMessageRequest as GetDiscussionMessage
    try:
        from telethon.tl.types import PeerChannel
    except Exception:
        from telethon.types import PeerChannel
    from telethon.errors import ChatAdminRequiredError, ChannelPrivateError

    assert TELEGRAM_API_ID and TELEGRAM_API_HASH, \
        "Заполните TELEGRAM_API_ID и TELEGRAM_API_HASH в .env"

    rows = []
    async with TelegramClient(session_name, int(TELEGRAM_API_ID), TELEGRAM_API_HASH) as client:
        for ch in channels:
            try:
                entity = await client.get_entity(ch)
            except Exception as e:
                print(f"[TG] Пропуск {ch}: {e}")
                continue

            fetched_posts = 0
            async for msg in client.iter_messages(entity, limit=limit):
                if not msg.message:
                    continue
                dt = msg.date
                if date_from and dt.date() < datetime.fromisoformat(date_from).date():
                    continue
                if date_to and dt.date() > datetime.fromisoformat(date_to).date():
                    continue
                if keywords and not contains_keywords(msg.message, keywords):
                    continue

                rows.append({
                    "platform": "telegram", "source": str(ch), "datatype": "post",
                    "datetime": dt.isoformat(), "text": msg.message or "",
                    "views": getattr(msg, "views", None),
                    "forwards": getattr(msg, "forwards", None),
                    "replies": getattr(msg, "replies", None),
                    "post_id": msg.id, "parent_post_id": None,
                })
                fetched_posts += 1

                # Комментарии из привязанного чата обсуждений (если есть и доступен)
                try:
                    full = await client(GetFullChannel(entity))
                    linked_id = getattr(full.full_chat, "linked_chat_id", None)
                    if not linked_id:
                        continue
                    disc = await client(GetDiscussionMessage(peer=entity, msg_id=msg.id))
                    if not disc or not getattr(disc, "messages", None):
                        continue
                    discussion_root = disc.messages[0]
                    linked = await client.get_entity(PeerChannel(linked_id))

                    c = 0
                    async for cm in client.iter_messages(linked, reply_to=discussion_root.id):
                        if not cm.message:
                            continue
                        cdt = cm.date
                        if date_from and cdt.date() < datetime.fromisoformat(date_from).date():
                            continue
                        if date_to and cdt.date() > datetime.fromisoformat(date_to).date():
                            continue
                        if keywords and not contains_keywords(cm.message, keywords):
                            continue
                        rows.append({
                            "platform": "telegram", "source": f"{ch}__comments",
                            "datatype": "comment", "datetime": cdt.isoformat(),
                            "text": cm.message or "", "views": None, "forwards": None,
                            "replies": None, "post_id": cm.id, "parent_post_id": msg.id,
                        })
                        c += 1
                        if c >= comment_limit_per_post:
                            break
                except (ChatAdminRequiredError, ChannelPrivateError):
                    continue
                except Exception as e:
                    print(f"[TG] Комментарии {ch}, пост {msg.id}: {e}")
                    continue

            print(f"[TG] {ch}: постов собрано {fetched_posts}")

    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 4. Сентимент-анализ (RuBERT → fallback Dostoevsky)
# ----------------------------------------------------------------------------
def sentiment_rubert(texts, batch_size=32, model_name="blanchefort/rubert-base-cased-sentiment"):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    from tqdm import tqdm
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    labels = ["neutral", "positive", "negative"]
    preds, scores = [], []
    for i in tqdm(range(0, len(texts), batch_size)):
        batch = texts[i:i + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        with torch.no_grad():
            prob = mdl(**enc).logits.softmax(-1).cpu().numpy()
        idx = prob.argmax(1)
        preds += [labels[j] for j in idx]
        scores += prob.max(1).tolist()
    return preds, scores


def sentiment_dostoevsky(texts):
    from dostoevsky.tokenization import RegexTokenizer
    from dostoevsky.models import FastTextSocialNetworkModel
    tok = RegexTokenizer()
    mdl = FastTextSocialNetworkModel(tokenizer=tok)
    res = mdl.predict(texts, k=1)
    mapping = {"neutral": "neutral", "positive": "positive", "negative": "negative",
               "skip": "neutral", "speech": "neutral"}
    preds, scores = [], []
    for r in res:
        if not r:
            preds.append("neutral"); scores.append(0.0); continue
        label = max(r, key=r.get)
        preds.append(mapping.get(label, "neutral")); scores.append(r.get(label, 0.0))
    return preds, scores


# ----------------------------------------------------------------------------
# 5. Тематическое моделирование (BERTopic)
# ----------------------------------------------------------------------------
def model_topics(docs):
    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer("ai-forever/sbert_large_nlu_ru")
    emb = embedder.encode(docs, show_progress_bar=True)
    topic_model = BERTopic(language="multilingual", verbose=True, calculate_probabilities=True)
    topics, _ = topic_model.fit_transform(docs, emb)
    return topics, topic_model.get_topic_info()


# ----------------------------------------------------------------------------
# 6. Визуализации
# ----------------------------------------------------------------------------
def build_visuals(df, out_dir=OUT_DIR):
    import matplotlib.pyplot as plt
    from wordcloud import WordCloud

    df["sentiment"].value_counts().plot(kind="bar", title="Тональность (все сообщения)")
    plt.tight_layout(); plt.savefig(f"{out_dir}/sent_bar.png", dpi=180); plt.close()

    by_date = pd.crosstab(pd.to_datetime(df["datetime"]).dt.date, df["sentiment"]).sort_index()
    by_date.plot(kind="line", title="Динамика тональности")
    plt.tight_layout(); plt.savefig(f"{out_dir}/sent_over_time.png", dpi=180); plt.close()

    terms = " ".join(df["text_lemmas"].dropna()).split()
    top_terms = pd.DataFrame(Counter(terms).most_common(25), columns=["term", "freq"])
    top_terms.set_index("term")["freq"].plot(kind="bar", title="Топ-25 лемм")
    plt.tight_layout(); plt.savefig(f"{out_dir}/top_terms.png", dpi=180); plt.close()

    if terms:
        WordCloud(width=1200, height=700, background_color="white") \
            .generate(" ".join(terms)).to_file(f"{out_dir}/wordcloud.png")
    print("Графики сохранены в:", out_dir)


# ----------------------------------------------------------------------------
# 7. Рекомендации (эвристики) и PPTX-отчёт
# ----------------------------------------------------------------------------
def build_recommendations(df):
    recs = []
    neg_topics = (df[df["sentiment"] == "negative"]["topic"].value_counts().head(5).index.tolist()
                  if "topic" in df.columns else [])
    peak_hours = pd.to_datetime(df["datetime"]).dt.hour.value_counts().head(3).index.tolist()
    recs.append("1) Публиковать разъяснения в часы пика обсуждений: "
                + ", ".join(f"{h}:00" for h in peak_hours))
    if neg_topics:
        recs.append("2) Подготовить FAQ/карточки по спорным темам (ID топиков): "
                    + ", ".join(map(str, neg_topics)))
    recs.append("3) Закрепить пост с визуальными примерами элементов дизайна и инфографикой.")
    recs.append("4) Отвечать в тредах на типичные возражения: читаемость номинала, узнаваемость.")
    recs.append("5) Обновлять еженедельную сводку реакции: доли позит./негат., ключевые нарративы.")
    return recs


def make_pptx(project_name, out_dir, recommendations):
    from pptx import Presentation
    from pptx.util import Inches
    prs = Presentation()
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = project_name
    s.placeholders[1].text = "Telegram: сентимент, темы, динамика, рекомендации"

    for title, img in [("Тональность", "sent_bar.png"),
                       ("Динамика тональности", "sent_over_time.png")]:
        s = prs.slides.add_slide(prs.slide_layouts[5])
        s.shapes.title.text = title
        path = os.path.join(out_dir, img)
        if os.path.exists(path):
            s.shapes.add_picture(path, Inches(0.6), Inches(1.6), width=Inches(9))

    s = prs.slides.add_slide(prs.slide_layouts[5]); s.shapes.title.text = "Ключевые темы"
    for img, left in [("top_terms.png", 0.6), ("wordcloud.png", 5.2)]:
        path = os.path.join(out_dir, img)
        if os.path.exists(path):
            s.shapes.add_picture(path, Inches(left), Inches(1.6), width=Inches(4.5))

    s = prs.slides.add_slide(prs.slide_layouts[1]); s.shapes.title.text = "Рекомендации"
    tf = s.placeholders[1].text_frame; tf.clear()
    for r in recommendations:
        p = tf.add_paragraph(); p.text = r; p.level = 0

    out_path = os.path.join(out_dir, "report_telegram.pptx")
    prs.save(out_path)
    return out_path


# ----------------------------------------------------------------------------
# 8. Оркестрация
# ----------------------------------------------------------------------------
def run():
    tg_df = asyncio.run(fetch_tg_with_comments(
        TG_CHANNELS, TG_LIMIT_PER_CHANNEL, DATE_FROM, DATE_TO,
        KEYWORDS, comment_limit_per_post=COMMENT_LIMIT_PER_POST,
    ))
    print("Найдено объектов (посты + комменты):", len(tg_df))
    if not len(tg_df):
        print("Данных нет — проверьте каналы/ключевые слова/даты.")
        return

    print(tg_df["datatype"].value_counts(dropna=False))

    tg_df["text_clean"] = tg_df["text"].apply(clean_text)
    tg_df["text_lemmas"] = tg_df["text_clean"].apply(lemmatize)
    tg_df["date"] = pd.to_datetime(tg_df["datetime"]).dt.date
    tg_df.to_csv(f"{OUT_DIR}/tg_raw.csv", index=False)

    try:
        tg_df["sentiment"], tg_df["sentiment_conf"] = sentiment_rubert(tg_df["text_clean"].fillna("").tolist())
        print("Метод сентимента: RuBERT")
    except Exception as e:
        print("RuBERT недоступен, fallback Dostoevsky:", e)
        tg_df["sentiment"], tg_df["sentiment_conf"] = sentiment_dostoevsky(tg_df["text_clean"].fillna("").tolist())
    tg_df.to_csv(f"{OUT_DIR}/tg_with_sentiment.csv", index=False)

    try:
        tg_df["topic"], topic_info = model_topics(tg_df["text_lemmas"].fillna("").tolist())
        tg_df.to_csv(f"{OUT_DIR}/tg_with_topics.csv", index=False)
        topic_info.to_csv(f"{OUT_DIR}/tg_topic_info.csv", index=False)
    except Exception as e:
        print("BERTopic пропущен:", e)

    build_visuals(tg_df)
    recs = build_recommendations(tg_df)
    for r in recs:
        print(r)
    pptx_path = make_pptx(PROJECT_NAME, OUT_DIR, recs)
    print("Отчёт:", pptx_path)


if __name__ == "__main__":
    run()
