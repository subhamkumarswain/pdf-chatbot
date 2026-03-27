# 📄 PDF Chatbot using RAG, LangChain & Groq

A powerful AI-powered PDF chatbot that lets you upload any PDF and ask questions about it. Built using Retrieval Augmented Generation (RAG) pipeline with LangChain, FAISS vector database, Google Gemini embeddings, and Groq LLaMA 3.1.

## 🚀 Demo
Upload any PDF → Process it → Ask questions → Get instant answers!

## 🛠️ Tech Stack
- **Frontend:** Streamlit
- **LLM:** Groq API (LLaMA 3.1 8B Instant)
- **Embeddings:** Google Gemini Embedding
- **Vector Store:** FAISS
- **Framework:** LangChain
- **Language:** Python

## ⚙️ How It Works
1. User uploads a PDF file
2. PDF text is extracted using PyPDF2
3. Text is split into chunks using LangChain Text Splitter
4. Chunks are converted to embeddings using Google Gemini
5. Embeddings are stored in FAISS vector database
6. User asks a question
7. Relevant chunks are retrieved from FAISS
8. Groq LLaMA 3.1 generates an answer from the retrieved chunks

## 📦 Installation

### 1. Clone the repository
```bash
git clone https://github.com/subhamkumarswain/pdf-chatbot.git
cd pdf-chatbot
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set up environment variables
Create a `.env` file in the root directory:
```
GROQ_API_KEY=your_groq_api_key_here
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 4. Run the app
```bash
streamlit run app.py
```

## 🔑 API Keys Required
- **Groq API Key** — Get it free from [console.groq.com](https://console.groq.com)
- **Google Gemini API Key** — Get it free from [aistudio.google.com](https://aistudio.google.com)

## 📁 Project Structure
```
pdf-chatbot/
├── app.py              # Main application file
├── requirements.txt    # Python dependencies
├── .env                # API keys (never share this!)
├── .gitignore          # Files to ignore in git
└── README.md           # Project documentation
```

## 🎯 Features
- Upload multiple PDF files at once
- Ask natural language questions
- Get detailed answers from PDF content
- Fast responses using Groq's LLaMA 3.1
- Clean and simple UI

## 🙋 Author
**Subham Kumar Swain**
- GitHub: [@subhamkumarswain](https://github.com/subhamkumarswain)

## 📝 License
This project is open source and available under the [MIT License](LICENSE).