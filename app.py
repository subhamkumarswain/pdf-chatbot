import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv()

EMBEDDING_MODEL = "models/gemini-embedding-001"

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(text)
    return chunks

def get_vector_store(chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")

def get_answer(user_question):
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    retriever = db.as_retriever()

    prompt_template = PromptTemplate.from_template("""
    Answer the question as detailed as possible from the provided context.
    If the answer is not in the context, say "Answer is not available in the PDF."
    Do not make up answers.

    Context: {context}
    Question: {question}
    Answer:
    """)

    model = ChatGroq(model="llama-3.1-8b-instant", temperature=0.3)

    chain = (
        RunnableParallel({"context": retriever, "question": RunnablePassthrough()})
        | prompt_template
        | model
        | StrOutputParser()
    )

    response = chain.invoke(user_question)
    st.write("**Answer:**", response)

def main():
    st.set_page_config(page_title="PDF Chatbot", page_icon="📄")
    st.header("📄 Chat with your PDF using Gemini + Groq")

    user_question = st.text_input("Ask a question from your PDF")
    if user_question:
        get_answer(user_question)

    with st.sidebar:
        st.title("Upload PDF")
        pdf_docs = st.file_uploader("Upload your PDF files", accept_multiple_files=True)
        if st.button("Process PDF"):
            with st.spinner("Processing..."):
                raw_text = get_pdf_text(pdf_docs)
                text_chunks = get_text_chunks(raw_text)
                get_vector_store(text_chunks)
                st.success("Done! Now ask your questions.")

if __name__ == "__main__":
    main()