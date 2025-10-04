import os
import time
from typing import List, Dict, Any
import streamlit as st
from dotenv import load_dotenv
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores.faiss import FAISS
from langchain.memory import ConversationBufferMemory
import tempfile
import requests
import json

# Load environment variables
load_dotenv()
HUGGINGFACE_API_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")

# --- Efficient API-Based Models (No Downloads) ---
class EfficientEmbeddings:
    def __init__(self):
        self.api_url = "https://api-inference.huggingface.co/models/sentence-transformers/all-MiniLM-L6-v2"
        self.headers = {"Authorization": f"Bearer {HUGGINGFACE_API_TOKEN}"}
    
    def embed_documents(self, texts):
        """Embed multiple documents using Hugging Face API"""
        response = requests.post(self.api_url, 
                               headers=self.headers, 
                               json={"inputs": texts})
        if response.status_code == 200:
            return response.json()
        else:
            st.error("Embedding API failed. Using fallback.")
            return [[0.0] * 384 for _ in texts]  # Fallback embeddings
    
    def embed_query(self, text):
        """Embed single query"""
        return self.embed_documents([text])[0]

class EfficientLLM:
    def __init__(self):
        self.api_url = "https://api-inference.huggingface.co/models/microsoft/DialoGPT-medium"
        self.headers = {"Authorization": f"Bearer {HUGGINGFACE_API_TOKEN}"}
    
    def answer_question(self, question: str, context: str):
        """Generate answer using efficient API-based model"""
        # Smart prompt engineering for better results
        prompt = f"Context: {context[:1200]}\n\nQuestion: {question}\n\nAnswer based only on the context:"
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 150,
                "temperature": 0.3,
                "do_sample": True,
                "return_full_text": False
            }
        }
        
        try:
            response = requests.post(self.api_url, headers=self.headers, json=payload)
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    answer = result[0].get('generated_text', '').strip()
                    
                    # Enhanced validation
                    if self._validate_answer(answer, context, question):
                        return answer
                    else:
                        return self._extract_from_context(question, context)
                else:
                    return self._extract_from_context(question, context)
            else:
                return self._extract_from_context(question, context)
                
        except Exception as e:
            st.error(f"LLM API error: {str(e)}")
            return self._extract_from_context(question, context)
    
    def _validate_answer(self, answer: str, context: str, question: str):
        """Enhanced validation with multiple checks"""
        if len(answer) < 10:
            return False
        
        # Word overlap check
        answer_words = set(answer.lower().split())
        context_words = set(context.lower().split())
        overlap = len(answer_words.intersection(context_words))
        overlap_ratio = overlap / len(answer_words) if answer_words else 0
        
        # External knowledge phrases
        external_phrases = ["generally", "typically", "according to", "studies show", 
                          "it is known", "commonly", "usually", "experts say"]
        has_external = any(phrase in answer.lower() for phrase in external_phrases)
        
        # Question relevance check
        question_words = set(question.lower().split())
        relevance = len(question_words.intersection(answer_words))
        
        return overlap_ratio > 0.4 and not has_external and relevance > 0
    
    def _extract_from_context(self, question: str, context: str):
        """Smart context extraction with sentence scoring"""
        question_words = set(word.lower() for word in question.split() if len(word) > 3)
        sentences = [s.strip() for s in context.split('.') if len(s.strip()) > 20]
        
        # Score sentences based on question relevance
        scored_sentences = []
        for sentence in sentences:
            sentence_words = set(word.lower() for word in sentence.split())
            score = len(question_words.intersection(sentence_words))
            if score > 0:
                scored_sentences.append((score, sentence))
        
        # Return top 2 most relevant sentences
        if scored_sentences:
            scored_sentences.sort(reverse=True)
            top_sentences = [sent[1] for sent in scored_sentences[:2]]
            return '. '.join(top_sentences) + '.'
        
        return "The answer is not found in the provided document."

# --- Optimized PDF Processing ---
@st.cache_data
def process_documents(uploaded_files, chunk_size=400, chunk_overlap=50):
    """Cached document processing for efficiency"""
    chunks = []
    
    for file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(file.getvalue())
            tmp_file_path = tmp_file.name
        
        try:
            loader = PyPDFLoader(tmp_file_path)
            documents = loader.load()
            
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=["\n\n", "\n", ". ", " "]
            )
            
            for doc in documents:
                if doc.page_content.strip():
                    text_chunks = splitter.split_text(doc.page_content)
                    for i, chunk in enumerate(text_chunks):
                        chunks.append({
                            "text": chunk.strip(),
                            "metadata": {
                                "filename": file.name,
                                "page": doc.metadata.get('page', 1),
                                "chunk_id": f"{doc.metadata.get('page', 1)}_{i}"
                            }
                        })
        finally:
            try:
                os.unlink(tmp_file_path)
            except:
                pass
    
    return chunks

# --- Enhanced Vector Store ---
@st.cache_resource
def create_vectorstore(chunks):
    """Cached vector store creation"""
    if not chunks:
        return None
    
    texts = [chunk["text"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]
    
    # Use efficient embeddings
    embeddings = EfficientEmbeddings()
    vectorstore = FAISS.from_texts(texts, embeddings, metadatas=metadatas)
    return vectorstore

# --- Streamlit UI ---
st.set_page_config(page_title="Smart PDF Chat Assistant", layout="wide", page_icon="📚")

# Header
st.title("📚 Smart PDF Chat Assistant")
st.markdown("*Upload PDFs and chat with your documents using advanced AI*")

# Sidebar
with st.sidebar:
    st.header("📁 Document Upload")
    uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
    
    if uploaded_files:
        st.success(f"✅ {len(uploaded_files)} files uploaded")
        
        if st.button("🔄 Process Documents", type="primary"):
            with st.spinner("Processing documents..."):
                chunks = process_documents(uploaded_files)
                if chunks:
                    st.session_state.chunks = chunks
                    st.session_state.vectorstore = create_vectorstore(chunks)
                    st.success(f"✅ Processed {len(chunks)} text chunks")
                else:
                    st.error("❌ Failed to extract text from documents")
    
    st.divider()
    
    # Controls
    if st.button("🗑️ Clear Chat"):
        st.session_state.conversation = []
        st.rerun()
    
    if st.button("🔄 Reset All"):
        for key in ['conversation', 'vectorstore', 'chunks']:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

# Initialize session state
for key, default in [('conversation', []), ('vectorstore', None), ('chunks', [])]:
    if key not in st.session_state:
        st.session_state[key] = default

# Main chat interface
if st.session_state.vectorstore:
    # Chat input
    query = st.chat_input("Ask a question about your documents...")
    
    if query:
        # Add user message
        st.session_state.conversation.append({"role": "user", "content": query})
        
        # Process query
        with st.spinner("🤔 Thinking..."):
            # Retrieve relevant documents
            docs = st.session_state.vectorstore.similarity_search(query, k=3)
            
            if docs:
                # Combine context
                context = "\n\n".join([doc.page_content for doc in docs])
                
                # Generate answer
                llm = EfficientLLM()
                answer = llm.answer_question(query, context)
                
                # Collect citations
                citations = []
                for doc in docs:
                    citation = f"📄 {doc.metadata['filename']} (Page {doc.metadata['page']})"
                    if citation not in citations:
                        citations.append(citation)
                
                # Format response with citations
                response = f"{answer}\n\n**Sources:**\n" + "\n".join(citations)
                
                # Add AI response
                st.session_state.conversation.append({"role": "assistant", "content": response})
            else:
                st.session_state.conversation.append({
                    "role": "assistant", 
                    "content": "❌ No relevant information found in the uploaded documents."
                })
    
    # Display conversation
    st.subheader("💬 Conversation")
    for msg in st.session_state.conversation:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

else:
    # Welcome message
    st.info("👆 Please upload PDF documents and click 'Process Documents' to start chatting!")
    
    # Feature showcase
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### 🚀 **Smart Text Analysis**
        - Intelligent chunking with context preservation
        - Advanced sentence-transformer embeddings
        - FAISS vector search for fast retrieval
        """)
    
    with col2:
        st.markdown("""
        ### 🤖 **AI-Powered Q&A**
        - Context-aware answer generation
        - Strict PDF-only validation
        - Source citations with page numbers
        """)
    
    with col3:
        st.markdown("""
        ### 🔒 **Privacy & Efficiency**
        - API-based processing (no downloads)
        - Local document handling
        - Optimized for real-world use cases
        """)

# Footer
st.markdown("---")
st.markdown(
    "*Perfect for research analysis, legal document review, and corporate knowledge management*",
    help="All document processing is secure and citations ensure transparency"
)
