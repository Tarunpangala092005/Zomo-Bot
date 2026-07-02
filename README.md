# 🍔 ZomoBot — AI-Powered Customer Support RAG Agent

A production-like AI support agent for food delivery platforms (Zomato/Swiggy style), built with **RAG (Retrieval-Augmented Generation)**, **LangChain**, **Google Gemini 2.5 Flash**, and **Streamlit**.

---

## 🏗️ Architecture

```
Customer Query
      │
      ▼
[Streamlit UI]
      │
      ▼
[LangChain RAG Pipeline]
      │
      ├──► [FAISS Vector Store] ──► Top-3 Similar Tickets
      │         (200 tickets)
      │
      ▼
[Google Gemini 2.5 Flash]
      │
      ▼
Empathetic Resolution Response
```

---

## 🚀 Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure your Gemini API Key
- Visit: https://aistudio.google.com/app/apikey
- Create a free API key
- Copy `.env.example` to `.env` and paste your key:
```bash
cp .env.example .env
# Edit .env and replace "your_gemini_api_key_here" with your actual key
```

> ⚠️ **Security**: Never commit your `.env` file to Git. It contains your private API key.

### 3. Run the app
```bash
streamlit run app.py
```

### 4. The app auto-loads your key from `.env`. You can also enter it in the sidebar.

---

## 📁 Project Structure

```
├── app.py                  # Main Streamlit application
├── rag_pipeline.py         # RAG chain: embeddings, FAISS, Gemini LLM
├── support_tickets.csv     # 200 synthetic food delivery support tickets
├── requirements.txt        # Python dependencies (all versions pinned)
├── .env                    # Your API key (never commit this)
├── .env.example            # Safe template for the .env file
└── README.md
```

---

## 📊 Dataset

200 synthetic tickets across 7 categories:

| Category     | Priority | Examples |
|-------------|----------|---------|
| Refund      | L2       | Duplicate charge, wrong order |
| Delivery    | L1       | Late delivery, wrong address |
| Food Quality| L2       | Cold food, missing items |
| Payment     | L2       | Failed payment, coupon issues |
| Account     | L2       | Login issues, suspended account |
| Restaurant  | L1       | Cancelled order, price mismatch |
| App Issues  | L1       | Crash, tracking, notifications |

---

## 🔧 Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend  | Streamlit |
| RAG Pipeline | LangChain |
| LLM | Google Gemini 2.5 Flash |
| Embeddings | Google embedding-001 |
| Vector Store | FAISS |
| Data | Synthetic CSV (200 tickets) |

---

## 💡 How RAG Works Here

1. **Indexing**: All 200 support tickets are converted into vector embeddings using Google's embedding model and stored in FAISS
2. **Retrieval**: When a customer asks a question, the top-3 most semantically similar past tickets are retrieved
3. **Generation**: Gemini uses those tickets as context to generate an empathetic, accurate resolution
4. **Result**: Accurate answers grounded in real past resolutions — no hallucinations!

> **Note**: The similarity scores shown in source ticket cards are semantic similarity estimates (cosine distance), not strict confidence probabilities. Scores closer to 100% indicate a closer semantic match.

---

## ⚠️ Deployment Note

Feedback logs (`feedback.csv`) are written to the local working directory. On cloud platforms like Streamlit Community Cloud, this directory is ephemeral and resets on each deployment restart. For persistent feedback collection, integrate a database (e.g. SQLite, Supabase) or use `st.secrets` for cloud-safe credential management.

---

## 📝 Resume Bullet Points

- Architected an end-to-end RAG system using LangChain and Google Gemini 2.5 Flash to automate food delivery customer support ticket resolution
- Processed and vectorized 200 historical support tickets using FAISS vector store for hallucination-free, context-grounded responses
- Built a Streamlit-based chat interface supporting 7 issue categories with L1/L2 priority triage and real-time source document transparency