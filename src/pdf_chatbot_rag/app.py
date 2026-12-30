import streamlit as st
from pdf_chatbot_rag.loader_processor import process_all_pdfs,chunk_pdfs
from pdf_chatbot_rag.embeddings import EmbeddingManager
from pdf_chatbot_rag.vector_store import VectorStore
from pdf_chatbot_rag.rag_retriever import RAGRetriever
from pdf_chatbot_rag.rag_pipeline import rag_advanced
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()
import os

st.header("PDF Chatbot")
st.info("Please process your Uploaded PDFs before asking your questions")
if "messages" not in st.session_state:
    st.session_state.messages=[]

uploaded_files=st.file_uploader(label="Upload PDF files",accept_multiple_files=True,type=["pdf"])

@st.cache_resource
def load_embedding_model():
    return EmbeddingManager()

@st.cache_resource
def create_vector_store():
    return VectorStore()

@st.cache_resource
def load_llm():
    return ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model="openai/gpt-oss-120b",
        temperature=0.1,
        max_tokens=1024
    )

llm = load_llm()

try:
    embedding_manager=load_embedding_model()
    Vector_Store=create_vector_store()
except Exception as e:
    st.error(f"Initialization failed : {e}")
    st.stop()

# processing pdfs 
if st.button("Process PDFS"):
    if uploaded_files:
            try:
                with st.spinner("Processing your pdf files..."):
                    # loading PDFS
                    all_pdfs,failed_files=process_all_pdfs(uploaded_files)
                    # creating chunks
                    chunks=chunk_pdfs(all_pdfs)
                    if chunks:
                        texts=[chunk.page_content for chunk in chunks]
                        # embedding
                        embeddings=embedding_manager.generate_embedding(texts)

                        st.success(f"Successfully processed {len(all_pdfs)} pages into {len(chunks)} chunks")
                        st.write("Embedding shape:", embeddings.shape)

                        # vector store
                        Vector_Store.add_documents(chunks,embeddings)

                    else:
                        st.error("No documents were processed")

                    if failed_files:
                        for file in failed_files:
                            st.error(f"Files failed to process : {file['file_name']}")

            except Exception as e:
                st.error(f"Processing failed : {e}")

    else:
        st.warning("First Upload files")


# answer section
st.subheader("Ask questions about your pdf")
for message in st.session_state.messages:
    with st.chat_message(message['role']):
        st.markdown(message['content'])

query=st.chat_input("Enter your question")

if query:
    st.session_state.messages.append({'role':'user','content':query})

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message('assistant'):
        with st.spinner("Generating response..."):
            try:
                rag_retriever = RAGRetriever(
                    Vector_Store,
                    embedding_manager
                )

                result = rag_advanced(
                    query,
                    rag_retriever,
                    llm,
                    top_k=5,
                    min_score=0.1,
                    return_context=True
                )
                answer=result['answer']
                st.markdown(answer)

                st.session_state.messages.append({'role':'assistant','content':answer})
                st.caption(f"Confidence score : {result['confidence']}")
            except Exception as e:
                st.error(f"Answer generation failed: {e}")
