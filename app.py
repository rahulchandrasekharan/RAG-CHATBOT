import os
import re
import io

import streamlit as st
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv

# ---------------------------------------------------------
# 1. Load API key securely from .env
# ---------------------------------------------------------
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# ---------------------------------------------------------
# 2. Streamlit page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Chatbot & RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Building AI Chatbots and RAG Chatbots")
st.caption("A practical demonstration using Gemini, Sentence Transformers and FAISS.")

with st.sidebar:
    st.header("Configuration")
    if GEMINI_API_KEY:
        st.success("Gemini API key loaded from .env")
    else:
        st.error("Gemini API key not found.")
        st.info("Add GEMINI_API_KEY=your_key to the .env file and restart the app.")

    model_name = st.selectbox(
        "Gemini model",
        ["gemini-3.5-flash-lite","gemini-2.5-flash", "gemini-2.0-flash"],
        index=0
    )
    st.divider()
    st.markdown("**Technology stack**")
    st.write("- Python + Streamlit")
    st.write("- Google Gemini API")
    st.write("- Sentence Transformers")
    st.write("- FAISS vector search")
    st.write("- PyPDF")

if not GEMINI_API_KEY:
    st.stop()


# ---------------------------------------------------------
# 3. Load embedding model once and reuse it
# ---------------------------------------------------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


# ---------------------------------------------------------
# 4. Extract text from uploaded PDF
# ---------------------------------------------------------
def extract_pdf_text(uploaded_file):
    pdf_bytes = uploaded_file.getvalue()
    reader = PdfReader(io.BytesIO(pdf_bytes))

    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append((page_number, page_text))

    return pages


# ---------------------------------------------------------
# 5. Split document text into overlapping chunks
# ---------------------------------------------------------
def split_into_chunks(pages, chunk_size=850, overlap=140):
    chunks = []

    for page_number, page_text in pages:
        cleaned_text = re.sub(r"\s+", " ", page_text).strip()

        start = 0
        while start < len(cleaned_text):
            end = min(start + chunk_size, len(cleaned_text))
            chunk_text = cleaned_text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page_number
                })

            if end >= len(cleaned_text):
                break

            start = end - overlap

    return chunks


# ---------------------------------------------------------
# 6. Convert chunks into embeddings and build FAISS index
# ---------------------------------------------------------
def build_faiss_index(chunks, embedding_model):
    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(embeddings, dtype="float32")

    # Inner product on normalized vectors is equivalent to cosine similarity.
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index


# ---------------------------------------------------------
# 7. Retrieve the most relevant chunks for a question
# ---------------------------------------------------------
def retrieve(question, embedding_model, index, chunks, top_k=4):
    question_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    question_embedding = np.asarray(question_embedding, dtype="float32")

    number_to_return = min(top_k, len(chunks))
    scores, indices = index.search(question_embedding, number_to_return)

    results = []
    for score, chunk_index in zip(scores[0], indices[0]):
        if chunk_index >= 0:
            results.append((float(score), chunks[int(chunk_index)]))

    return results


# ---------------------------------------------------------
# 8. Send a prompt to Gemini
# ---------------------------------------------------------
def ask_gemini(prompt, selected_model):
    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model=selected_model,
        contents=prompt
    )
    return response.text or "I couldn't generate a text response."


# ---------------------------------------------------------
# 9. Create three application tabs
# ---------------------------------------------------------
normal_tab, rag_tab, explain_tab = st.tabs([
    "💬 Normal Chatbot",
    "📚 RAG Chatbot",
    "⚙️ How It Works"
])


# =========================================================
# TAB 1: NORMAL CHATBOT
# =========================================================
with normal_tab:
    st.subheader("Normal AI Chatbot")
    st.write(
        "This chatbot sends your question directly to Gemini. "
        "It does not search an uploaded document."
    )

    if "normal_messages" not in st.session_state:
        st.session_state.normal_messages = []

    for message in st.session_state.normal_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_question = st.chat_input(
        "Ask a question to the normal chatbot...",
        key="normal_chat_input"
    )

    if user_question:
        st.session_state.normal_messages.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Gemini is thinking..."):
                try:
                    answer = ask_gemini(user_question, model_name)
                    st.markdown(answer)
                except Exception as error:
                    answer = f"An error occurred: {error}"
                    st.error(answer)

        st.session_state.normal_messages.append({
            "role": "assistant",
            "content": answer
        })

    if st.button("Clear normal chat"):
        st.session_state.normal_messages = []
        st.rerun()


# =========================================================
# TAB 2: RAG CHATBOT
# =========================================================
with rag_tab:
    st.subheader("Chat with Your PDF (RAG)")
    st.write(
        "Upload a text-based PDF, process it, and ask questions. "
        "The application retrieves relevant passages before asking Gemini to answer."
    )

    uploaded_pdf = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"],
        key="rag_pdf_uploader"
    )

    if st.button("Process PDF", type="primary"):
        if uploaded_pdf is None:
            st.warning("Please upload a PDF first.")
        else:
            with st.spinner("Extracting, chunking and indexing the PDF..."):
                try:
                    extracted_pages = extract_pdf_text(uploaded_pdf)

                    if not extracted_pages:
                        st.error(
                            "No selectable text was found. "
                            "This demo does not include OCR for scanned PDFs."
                        )
                    else:
                        document_chunks = split_into_chunks(extracted_pages)

                        if not document_chunks:
                            st.error("No usable text chunks were created.")
                        else:
                            embedding_model = load_embedding_model()
                            vector_index = build_faiss_index(
                                document_chunks,
                                embedding_model
                            )

                            st.session_state.rag_chunks = document_chunks
                            st.session_state.rag_index = vector_index
                            st.session_state.rag_filename = uploaded_pdf.name
                            st.session_state.rag_messages = []

                            st.success(
                                f"Processed {uploaded_pdf.name}: "
                                f"{len(extracted_pages)} text pages and "
                                f"{len(document_chunks)} chunks indexed."
                            )
                except Exception as error:
                    st.error(f"Could not process this PDF: {error}")

    if "rag_index" in st.session_state and "rag_chunks" in st.session_state:
        st.success(f"Ready to chat with: {st.session_state.rag_filename}")

        if "rag_messages" not in st.session_state:
            st.session_state.rag_messages = []

        for message in st.session_state.rag_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        rag_question = st.chat_input(
            "Ask a question about the uploaded PDF...",
            key="rag_chat_input"
        )

        if rag_question:
            st.session_state.rag_messages.append({
                "role": "user",
                "content": rag_question
            })

            with st.chat_message("user"):
                st.markdown(rag_question)

            with st.chat_message("assistant"):
                with st.spinner("Searching the PDF and generating an answer..."):
                    try:
                        embedding_model = load_embedding_model()

                        retrieved_results = retrieve(
                            rag_question,
                            embedding_model,
                            st.session_state.rag_index,
                            st.session_state.rag_chunks,
                            top_k=4
                        )

                        context_parts = []
                        for score, chunk in retrieved_results:
                            context_parts.append(
                                f"[Page {chunk['page']}]\n{chunk['text']}"
                            )

                        context = "\n\n".join(context_parts)

                        rag_prompt = f"""
You are a helpful assistant answering questions using the supplied document context.

Rules:
1. Answer using only the information in the context below.
2. If the answer is not present in the context, clearly say that you could not find it in the uploaded document.
3. Do not invent names, dates, policies, numbers or facts.
4. Mention the relevant page number when possible.
5. Give a clear and concise answer.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{rag_question}
"""

                        answer = ask_gemini(rag_prompt, model_name)
                        st.markdown(answer)

                        with st.expander("View retrieved source passages"):
                            for rank, (score, chunk) in enumerate(
                                retrieved_results, start=1
                            ):
                                st.markdown(
                                    f"**Source {rank} — Page {chunk['page']} "
                                    f"— Similarity: {score:.3f}**"
                                )
                                st.write(chunk["text"])
                                st.divider()

                    except Exception as error:
                        answer = f"An error occurred: {error}"
                        st.error(answer)

            st.session_state.rag_messages.append({
                "role": "assistant",
                "content": answer
            })
    else:
        st.info("Upload a PDF and click **Process PDF** to begin.")


# =========================================================
# TAB 3: EXPLANATION
# =========================================================
with explain_tab:
    st.subheader("How the RAG chatbot works")

    st.markdown("""
    **Document preparation**
    1. Upload a PDF.
    2. PyPDF extracts text from each page.
    3. The text is split into smaller, overlapping chunks.
    4. Sentence Transformers converts each chunk into an embedding.
    5. FAISS stores the embeddings for similarity search.

    **Question answering**
    1. The user asks a question.
    2. The question is converted into an embedding.
    3. FAISS retrieves the most similar document chunks.
    4. The retrieved passages are added to a prompt.
    5. Gemini generates an answer using that context.

    **Key idea:** RAG retrieves relevant information at question time. It does not retrain or fine-tune the language model.
    """)

    st.info(
        "This is an educational prototype. It uses in-memory indexing, "
        "basic chunking and similarity search. It is not a production-ready system."
    )
