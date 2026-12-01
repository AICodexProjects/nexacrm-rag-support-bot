import streamlit as st
import os
import chromadb
import re
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from rank_bm25 import BM25Okapi # 🆕 PRO: Импорт BM25

# --- НАСТРОЙКИ ---
DEFAULT_API_KEY = "" 
TATNET_BASE_URL = "https://ai.tatnet.cloud/v1"
LLM_MODEL = "glm-5.2"

st.set_page_config(page_title="NexaCRM Support RAG (PRO)", layout="wide")
st.title("🤖 AI-оператор поддержки NexaCRM (Hybrid RAG)")

# 1. Загрузка модели эмбеддингов
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

embedder = load_embedding_model()

# 2. Инициализация ChromaDB
@st.cache_resource
def get_chroma_client():
    return chromadb.PersistentClient(path="./chroma_db_v2")

client = get_chroma_client()
collection = client.get_or_create_collection(name="nexacrm_knowledge")

# Функция сохранения чанка
def save_chunk(chunk_text, chunk_idx, filename):
    chunk_id = f"{filename}_chunk_{chunk_idx}"
    source = filename.replace(".md", "").upper()
    embedding = embedder.encode(chunk_text).tolist()
    # 🆕 PRO: Можно добавить метаданные section и version, если они есть в тексте
    collection.add(
        ids=[chunk_id],
        embeddings=[embedding],
        documents=[chunk_text],
        metadatas=[{"source": source, "filename": filename}]
    )

# Функция чтения и нарезки документов
def load_and_chunk_documents():
    if collection.count() > 0:
        return 
    
    kb_path = "knowledge_base"
    if not os.path.exists(kb_path):
        st.error(f"Папка {kb_path} не найдена!")
        return

    for filename in os.listdir(kb_path):
        if filename.endswith(".md"):
            filepath = os.path.join(kb_path, filename)
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            if not content.strip(): continue
                
            paragraphs = content.split("\n\n")
            current_chunk = ""
            chunk_idx = 0

            for p in paragraphs:
                if len(current_chunk) + len(p) < 1000:
                    current_chunk += p + "\n\n"
                else:
                    if current_chunk.strip():
                        save_chunk(current_chunk, chunk_idx, filename)
                        chunk_idx += 1
                    current_chunk = p + "\n\n"
            
            if current_chunk.strip():
                save_chunk(current_chunk, chunk_idx, filename)

    st.success("База знаний успешно проиндексирована!")

load_and_chunk_documents()

# 🆕 PRO: Инициализация BM25 индекса на основе данных из Chroma
@st.cache_resource
def init_bm25_index():
    # Достаем все документы и их ID из Chroma
    all_data = collection.get()
    if not all_data['documents']:
        return None, [], [], []
    
    docs = all_data['documents']
    metadatas = all_data['metadatas']
    ids = all_data['ids']
    
    # Токенизация для BM25 (простая очистка от знаков препинания и приведение к нижнему регистру)
    tokenized_corpus = [re.findall(r'\w+', doc.lower()) for doc in docs]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, docs, metadatas, ids

bm25, all_docs, all_metadatas, all_ids = init_bm25_index()

# 🆕 PRO: Функция гибридного поиска (Vector + BM25 + RRF)
def hybrid_search(query, top_k=3):
    if not bm25:
        return [], [], []

    # 1. Векторный поиск (Vector)
    query_embedding = embedder.encode(query).tolist()
    vector_results = collection.query(query_embeddings=[query_embedding], n_results=5)
    vector_ids = vector_results['ids'][0]
    
    # 2. Поиск по ключевым словам (BM25)
    tokenized_query = re.findall(r'\w+', query.lower())
    bm25_scores = bm25.get_scores(tokenized_query)
    # Получаем индексы топ-5 результатов
    top_n_bm25_idx = np.argsort(bm25_scores)[::-1][:5]
    bm25_ids = [all_ids[i] for i in top_n_bm25_idx if bm25_scores[i] > 0] # Берем только те, где есть совпадения

    # 3. Reciprocal Rank Fusion (RRF)
    # Формула: score = 1 / (k + rank). k обычно = 60
    rrf_scores = {}
    k = 60
    
    for rank, doc_id in enumerate(vector_ids):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + (1 / (k + rank + 1))
        
    for rank, doc_id in enumerate(bm25_ids):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + (1 / (k + rank + 1))
        
    # Сортируем по убыванию RRF-скора и берем top_k
    sorted_final_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    final_ids = [item[0] for item in sorted_final_ids]

    # Собираем финальные документы для LLM
    final_docs = []
    final_meta = []
    for f_id in final_ids:
        idx = all_ids.index(f_id)
        final_docs.append(all_docs[idx])
        final_meta.append(all_metadatas[idx])
        
    # Для диагностики возвращаем то, что нашли каналы
    vector_debug = [{"id": vid, "text": all_docs[all_ids.index(vid)]} for vid in vector_ids]
    bm25_debug = [{"id": bid, "text": all_docs[all_ids.index(bid)]} for bid in bm25_ids]

    return final_docs, final_meta, (vector_debug, bm25_debug)


# --- ИНТЕРФЕЙС ---
with st.sidebar:
    st.header("Настройки API")
    api_key = st.text_input("API Key (TatNet)", value=DEFAULT_API_KEY, type="password")
    st.info(f"Используемая модель: {LLM_MODEL}")
    
    if st.button("🔄 Очистить базу знаний"):
        try:
            client.delete_collection("nexacrm_knowledge")
            st.success("База данных удалена! Перезагрузка...")
            st.rerun() 
        except Exception as e:
            st.warning(f"Ошибка при очистке: {e}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            st.caption(f"📚 Источники: {message['sources']}")

# --- ЛОГИКА ОТВЕТА ---
if prompt := st.chat_input("Задайте вопрос по работе NexaCRM..."):
    if not api_key:
        st.warning("Пожалуйста, введите API Key в боковой панели!")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Выполняю гибридный поиск (BM25 + Векторы)..."):
            
            # 🆕 PRO: Вызов гибридного поиска
            retrieved_chunks, retrieved_metas, debug_info = hybrid_search(prompt, top_k=3)
            
            if retrieved_chunks:
                sources = set([meta['source'] for meta in retrieved_metas])
                sources_str = ", ".join(sources)
                context_text = "\n\n---\n\n".join(retrieved_chunks)
            else:
                sources_str = ""
                context_text = ""

            system_prompt = """Ты — вежливый и компетентный оператор поддержки NexaCRM. 
Твоя задача — отвечать на вопросы пользователей, опираясь ИСКЛЮЧИТЕЛЬНО на предоставленный текст документации.
Если в тексте есть ответ, дай его развернуто и по делу. 
В конце ответа укажи, из какого источника взята информация (например: [BILLING, ACCESS]).
Если ответа в тексте нет, честно напиши: "В документации нет информации по этому вопросу". Не выдумывай факты."""

            user_prompt = f"""Контекст из базы знаний:
{context_text}

Вопрос пользователя: {prompt}
"""
            
            client_api = OpenAI(base_url=TATNET_BASE_URL, api_key=api_key)
            
            try:
                response = client_api.chat.completions.create(
                    model=LLM_MODEL,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.1 
                )
                answer = response.choices[0].message.content
            except Exception as e:
                answer = f"Ошибка API: {e}"
                sources_str = ""

            st.markdown(answer)
            if sources_str:
                st.caption(f"📚 Источники: {sources_str}")
            
            # 🆕 PRO: Блок диагностики с вкладками
            with st.expander("🛠️ Диагностика поиска (PRO)"):
                if retrieved_chunks:
                    vector_debug, bm25_debug = debug_info
                    
                    tab1, tab2, tab3 = st.tabs(["🎯 Итоговый контекст LLM", "🧠 Векторный поиск", "🔤 BM25 (Ключевые слова)"])
                    
                    with tab1:
                        st.write("Эти фрагменты были отправлены в нейросеть после объединения (RRF):")
                        for i, chunk in enumerate(retrieved_chunks):
                            st.info(f"**Фрагмент {i+1}:**\n{chunk}")
                            
                    with tab2:
                        st.write("Что нашла семантическая модель:")
                        for item in vector_debug:
                            st.text_area("Фрагмент", item['text'], height=100, key=f"v_{item['id']}")
                            
                    with tab3:
                        st.write("Что нашел поиск по точным совпадениям (BM25):")
                        for item in bm25_debug:
                            st.text_area("Фрагмент", item['text'], height=100, key=f"b_{item['id']}")
                else:
                    st.warning("Ничего не найдено в базе знаний.")

            st.session_state.messages.append({
                "role": "assistant", 
                "content": answer,
                "sources": sources_str
            })