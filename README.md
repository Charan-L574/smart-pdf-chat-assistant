# 📚 Smart PDF Chat Assistant

A conversational AI application built with Streamlit that allows users to upload and interact with multiple PDF documents through an intelligent chat interface.

## 🚀 What It Does

This application transforms how you work with PDF documents by enabling natural language conversations with your files. Upload multiple PDFs, ask questions, and get accurate answers with source citations - all powered by advanced AI and running locally for privacy.

## ✨ Features

- **Multi-PDF Support**: Upload and analyze multiple PDF documents simultaneously
- **Intelligent Chat Interface**: Ask questions in natural language
- **Smart Text Processing**: Context-preserving chunking with overlap for better understanding
- **Semantic Search**: Advanced sentence-transformer embeddings with FAISS vector search
- **AI-Powered Responses**: Context-aware answer generation using Hugging Face DialoGPT
- **Source Citations**: Every answer includes filename and page number references
- **Answer Validation**: Multi-criteria validation ensures responses come from your documents
- **Privacy-First**: All document processing happens locally on your machine
- **Conversation Memory**: Chat history maintained throughout your session

## 🛠️ Technology Stack

- **Frontend**: Streamlit for the web interface
- **Document Processing**: LangChain and PyPDFLoader for PDF text extraction
- **Text Analysis**: RecursiveCharacterTextSplitter for intelligent chunking
- **Embeddings**: Sentence-Transformers via Hugging Face API
- **Vector Search**: FAISS for fast similarity search
- **AI Model**: Hugging Face DialoGPT for conversational responses
- **Security**: Python-dotenv for secure API key management

## 🎯 How It Works

1. **Upload**: Add your PDF documents through the sidebar interface
2. **Process**: The app extracts text, creates intelligent chunks, and generates embeddings
3. **Index**: Documents are stored in a FAISS vector database for fast retrieval
4. **Query**: Ask questions in natural language through the chat interface
5. **Search**: The system finds the most relevant document sections using semantic search
6. **Generate**: AI creates context-aware answers based on your documents
7. **Validate**: Multi-step validation ensures answers come from your PDFs
8. **Cite**: Responses include source attribution with filename and page numbers

## 📋 Prerequisites

- Python 3.8 or higher
- Hugging Face API token (free account)
- 4GB+ RAM recommended

## 🚀 Quick Start

### 1. Setup
```bash
# Clone the repository
git clone https://github.com/Charan-L574/smart-pdf-chat-assistant.git
cd smart-pdf-chat-assistant

# Install dependencies
pip install -r requirements.txt

# Setup environment variables
copy .env.example .env
# Edit .env and add your Hugging Face API token
```

### 2. Get API Token
1. Visit [Hugging Face Settings](https://huggingface.co/settings/tokens)
2. Create a new token with "Read" permissions
3. Add to `.env` file: `HUGGINGFACE_API_TOKEN=your_token_here`

### 3. Run
```bash
streamlit run app.py
```

## 📖 Usage Guide

1. **Upload Documents**: Click "Upload PDF files" in the sidebar and select your documents
2. **Process Files**: Click "Process Documents" to analyze and index your PDFs
3. **Start Chatting**: Type questions about your documents in the chat interface
4. **Review Answers**: Get responses with source citations showing exactly where information came from
5. **Manage Session**: Use "Clear Chat" or "Reset All" buttons as needed

## 🎯 Perfect For

- **Researchers**: Analyze multiple research papers and literature
- **Students**: Study materials with intelligent questioning
- **Legal Professionals**: Review contracts and legal documents with precise citations
- **Business Users**: Corporate knowledge management and document analysis
- **Anyone**: Who needs to extract insights from PDF documents quickly and accurately

## 🔒 Privacy & Security

- **Local Processing**: Your documents are processed on your machine, never uploaded
- **Secure Storage**: API keys stored safely in environment variables
- **Temporary Files**: Uploaded files are automatically cleaned up after processing
- **No Data Retention**: No conversation or document data is stored externally

## ⚙️ Configuration

The application uses optimized settings for best performance:
- **Chunk Size**: 400 characters for optimal context
- **Overlap**: 50 characters to preserve context between chunks
- **Embeddings**: 384-dimensional vectors for efficient processing
- **Temperature**: 0.3 for balanced accuracy and creativity
- **Validation**: Multiple criteria ensure high-quality responses
