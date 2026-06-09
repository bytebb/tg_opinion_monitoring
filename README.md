# Telegram Opinion Monitoring — социальный мониторинг мнений

Пайплайн для сбора и анализа общественного мнения в Telegram: собирает посты **и комментарии** из тематических каналов, прогоняет их через NLP-обработку (очистка, лемматизация, сентимент-анализ, тематическое моделирование) и формирует визуализации, частотные сводки и авто-отчёт (PPTX) с рекомендациями.

**Демо-кейс:** мониторинг реакции на новый дизайн банкноты 500 ₽ (источники: каналы и чаты обсуждений ЦБ РФ и новостных сообществ).

## Что демонстрирует проект
- **Сбор данных (data engineering):** работа с Telegram API (Telethon), сбор постов и комментариев из привязанных чатов обсуждений, связка `комментарий → пост`, фильтрация по ключевым словам и датам, устойчивость к разным версиям API и ошибкам доступа.
- **NLP-обработка:** очистка текста, лемматизация (`razdel` + `pymorphy3`), русские стоп-слова.
- **Сентимент-анализ:** модель **RuBERT** (`transformers`, GPU-батчи, softmax-уверенность) с резервным методом **Dostoevsky** (FastText).
- **Тематическое моделирование:** **BERTopic** на эмбеддингах `sentence-transformers` (sbert_large_nlu_ru).
- **Аналитика и визуализация:** динамика тональности по дням, топ-леммы, биграммы/триграммы, облако слов.
- **Insight → action:** эвристические рекомендации по коммуникации и автоматическая сборка презентации-отчёта (`python-pptx`).

## Архитектура пайплайна
```
Telegram API (посты + комментарии)
        │
        ▼
  Очистка + лемматизация (razdel, pymorphy3)
        │
        ├──► Сентимент (RuBERT → fallback Dostoevsky)
        ├──► Темы (BERTopic + sentence-transformers)
        └──► Частоты (слова / биграммы / триграммы)
        │
        ▼
  Визуализации (динамика тональности, топ-термины, wordcloud)
        │
        ▼
  Авто-отчёт PPTX + рекомендации
```

## Технологии
Python · Telethon · pandas · numpy · transformers / torch (RuBERT) · sentence-transformers · BERTopic · Dostoevsky · razdel · pymorphy3 · nltk · matplotlib · wordcloud · python-pptx

## Запуск
1. Установить зависимости:
   ```bash
   pip install -r requirements.txt
   python -c "import nltk; nltk.download('stopwords')"
   ```
2. Получить `api_id` и `api_hash` на https://my.telegram.org и положить их в `.env` (см. `.env.example`):
   ```
   TELEGRAM_API_ID=...
   TELEGRAM_API_HASH=...
   ```
3. Запустить:
   ```bash
   python opinion_monitoring.py
   ```
   Результаты (CSV, графики, PPTX-отчёт) появятся в папке `outputs_tg/`.

## Результаты (пример)
- `tg_raw.csv` / `tg_with_sentiment.csv` / `tg_with_topics.csv` — корпус с разметкой;
- `sent_bar.png`, `sent_over_time.png`, `top_terms.png`, `wordcloud.png` — визуализации;
- `report_telegram.pptx` — итоговая презентация с выводами и рекомендациями.

> ⚠️ Конфиденциальные данные (`.env`, файлы сессии `.session`, выгрузки `outputs_*`) исключены из репозитория через `.gitignore`.
