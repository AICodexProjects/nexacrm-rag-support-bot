# 🤖 NexaCRM AI Support Operator (Hybrid RAG)

Умный AI-ассистент техподдержки для CRM-системы NexaCRM. Отвечает на вопросы пользователей, опираясь строго на базу знаний, и предоставляет ссылки на источники.

## 🚀 Ключевые особенности (Features)
*   **Настоящий RAG:** Использует векторный поиск (ChromaDB + SentenceTransformers) для поиска по смыслу.
*   **Hybrid Search:** Объединяет семантический поиск и поиск по ключевым словам (BM25) для высокой точности на кодах ошибок и точных названиях.
*   **RRF (Reciprocal Rank Fusion):** Умное объединение результатов двух поисковиков в единый ранжированный список.
*   **Прозрачная диагностика (Observability):** В интерфейсе отображается, какие чанки нашли векторы, какие нашел BM25, и что в итоге попало в контекст LLM.
*   **Anti-Hallucination:** Если в базе знаний нет ответа, бот честно сообщает об этом, не выдумывая факты.

## 🛠️ Технологический стек
*   **Язык:** Python
*   **UI:** Streamlit
*   **Векторная БД:** ChromaDB
*   **Эмбеддинги:** `all-MiniLM-L6-v2`
*   **Поиск по ключевым словам:** `rank_bm25`
*   **LLM:** TatNet API (GLM-5.2)

## ⚙️ Как запустить локально
1. Клонируйте репозиторий:
   ```bash
   git clone https://github.com/AICodexProjects/nexacrm-rag-support-bot.git

   https://github.com/AICodexProjects/nexacrm-rag-support-bot/blob/main/4.png?raw=true

   https://github.com/AICodexProjects/nexacrm-rag-support-bot/blob/main/2.png?raw=true

   
