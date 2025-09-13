import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import LlamaCpp
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.prompts import ChatPromptTemplate
from huggingface_hub import hf_hub_download
import os

# -------- PAGE CONFIG --------
st.set_page_config(page_title="PDF Chatbot", layout="wide")
st.title("📄 PDF Chatbot with TinyLlama")

# -------- SESSION STATE --------
if "qa" not in st.session_state:
    st.session_state.qa = None
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "llm" not in st.session_state:
    st.session_state.llm = None
if "current_pdf" not in st.session_state:
    st.session_state.current_pdf = None
if "conversation" not in st.session_state:
    st.session_state.conversation = []  # List of past messages

# -------- UPLOAD PDF --------
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    # If new PDF, reset QA chain and conversation
    if st.session_state.current_pdf != uploaded_file.name:
        st.session_state.current_pdf = uploaded_file.name
        st.session_state.qa = None
        st.session_state.vectorstore = None
        st.session_state.conversation = []

        with st.spinner("Processing PDF..."):
            # Save uploaded PDF
            pdf_path = f"uploaded_{uploaded_file.name}"
            with open(pdf_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            # Load PDF
            loader = PyPDFLoader(pdf_path)
            docs = loader.load()

            # Split text
            splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
            chunks = splitter.split_documents(docs)

            # Embeddings & FAISS
            embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            vectorstore_path = f"faiss_index_{uploaded_file.name}"

            if os.path.exists(vectorstore_path):
                st.info("Loading FAISS index...")
                vectorstore = FAISS.load_local(vectorstore_path, embeddings, allow_dangerous_deserialization=True)
            else:
                st.info("Creating FAISS index...")
                vectorstore = FAISS.from_documents(chunks, embeddings)
                vectorstore.save_local(vectorstore_path)

            st.session_state.vectorstore = vectorstore

            # Load Llama model once
            if st.session_state.llm is None:
                st.info("Loading LLM model...")
                model_path = hf_hub_download(
                    repo_id="TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
                    filename="tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
                )
                llm = LlamaCpp(
                    model_path=model_path,
                    n_ctx=1024,
                    n_threads=8,
                    n_gpu_layers=20,
                    temperature=0.1,
                    verbose=False,
                    use_mmap=True
                )
                st.session_state.llm = llm
            else:
                llm = st.session_state.llm

            # Prompt & QA chain
            prompt = ChatPromptTemplate.from_template("""
            You are a helpful assistant. Use the following context to answer questions user asked also answer question in one by one steps when needed :

            {context}

            Question: {input}
            Answer:
            """)

            retriever = vectorstore.as_retriever(search_kwargs={"k": 1})
            doc_chain = create_stuff_documents_chain(llm, prompt)
            st.session_state.qa = create_retrieval_chain(retriever, doc_chain)
            st.success("PDF processing complete!")

# -------- CHAT INTERFACE --------
if st.session_state.qa:
    with st.form(key="chat_form", clear_on_submit=True):
        query = st.text_input("Ask a question about the PDF:", key="user_input")
        submit_button = st.form_submit_button(label="Ask")

        if submit_button and query:
            with st.spinner("Generating answer..."):
                result = st.session_state.qa.invoke({"input": query})

                # Extract answer safely
                answer = None
                if isinstance(result, dict):
                    for key in ["answer", "result", "output_text"]:
                        if key in result:
                            answer = result[key]
                            break
                if answer is None:
                    answer = str(result)

                # Save conversation in session_state
                st.session_state.conversation.append({"user": query, "bot": answer})

# -------- DISPLAY CONVERSATION (latest on top) --------
if st.session_state.conversation:
    st.subheader("Conversation")
    for msg in reversed(st.session_state.conversation):  # Latest on top
        st.markdown(f"**You:** {msg['user']}")
        st.markdown(f"**Bot:** {msg['bot']}")
        st.markdown("---")