import os
import time
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

# FIX: In langchain v1.x, chains moved to langchain_classic
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain


def load_and_process_tickets(csv_path="support_tickets.csv"):
    """Reads support_tickets.csv and converts rows into LangChain Document formats."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Could not locate database file: '{csv_path}'")

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    df['customer_query'] = df['customer_query'].fillna('')
    df['resolution']     = df['resolution'].fillna('')
    df['category']       = df['category'].fillna('General')
    df['priority']       = df['priority'].fillna('L1')
    df['status']         = df['status'].fillna('Closed')
    df['rating']         = df['rating'].fillna(5)

    documents = []
    for _, row in df.iterrows():
        page_content = (
            f"Category: {row['category']}\n"
            f"User Query: {row['customer_query']}\n"
            f"Resolution: {row['resolution']}"
        )
        metadata = {
            "ticket_id":  str(row['ticket_id']),
            "category":   row['category'],
            "priority":   row['priority'],
            "query":      row['customer_query'],
            "resolution": row['resolution'],
            "status":     row['status'],
            "rating":     str(row['rating']),
        }
        documents.append(Document(page_content=page_content, metadata=metadata))

    return documents, df


def _build_vectorstore_batched(docs, embeddings, batch_size: int = 80, pause: float = 62.0):
    """
    Builds FAISS index in batches to stay within the free-tier rate limit.
    Free tier: 100 embed requests/min per model.
    batch_size=80 leaves headroom; pause=62s resets the quota window safely.
    """
    if not docs:
        raise ValueError("No documents to embed.")

    # First batch — initialises the vectorstore
    vectorstore = FAISS.from_documents(docs[:batch_size], embeddings)

    # Remaining batches
    for start in range(batch_size, len(docs), batch_size):
        batch = docs[start: start + batch_size]
        print(f"  Rate-limit pause ({pause}s) after {start} tickets...")
        time.sleep(pause)
        vectorstore.add_documents(batch)

    return vectorstore


def build_rag_chain(api_key: str):
    """Initializes embeddings, vector store, and builds the complete RAG pipeline."""
    os.environ["GOOGLE_API_KEY"] = api_key

    # 1. Models — compatible with langchain-google-genai v4.x
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.2,
        max_output_tokens=1000,
    )

    # 2. Vector Store — batched to respect free-tier quota (100 req/min)
    docs, df = load_and_process_tickets("support_tickets.csv")
    vectorstore = _build_vectorstore_batched(docs, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 3. Prompt
    system_prompt = (
        "You are ZomoBot, an empathetic, highly efficient customer support AI for a food delivery platform.\n"
        "Use the following pieces of retrieved past ticket resolutions to resolve the user's issue.\n"
        "Keep your response concise, friendly, and actionable (2–4 sentences max).\n"
        "If you do not know the answer or cannot find a matching historical context, say that "
        "you are escalating this matter to a human support specialist.\n\n"
        "Retrieved Ticket Context:\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 4. Chains — using langchain_classic for v1.x compatibility
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    return rag_chain, vectorstore, df


def get_similar_tickets(vectorstore, query: str, k: int = 3):
    """
    Retrieves top-k similar documents with a semantic similarity score (0.0–1.0).
    Note: scores are cosine similarity estimates, not strict confidence values.
    """
    results = vectorstore.similarity_search_with_relevance_scores(query, k=k)
    return [(doc, max(0.0, min(1.0, score))) for doc, score in results]