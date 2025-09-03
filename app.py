from langchain_community.document_loaders import WebBaseLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from dotenv import load_dotenv
import streamlit as st
import os
import time
import nest_asyncio

nest_asyncio.apply()

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
openai_api_key = os.getenv("OPENAI_API_KEY")

if "vector" not in st.session_state:
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small", openai_api_key=openai_api_key
    )

    loader = WebBaseLoader("https://docs.smith.langchain.com/")
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    final_docs = text_splitter.split_documents(docs)

    st.session_state.vector = FAISS.from_documents(final_docs, embeddings)

st.title("🤖 GROQ Inferencing based Chatbot")

llm = ChatGroq(groq_api_key=groq_api_key, model="llama-3.1-8b-instant")

prompt = ChatPromptTemplate.from_template(
    """
    You are a helpful assistant. 
    Answer the question based only on the provided context.
    Be concise and accurate.

    <context>
    {context}
    </context>

    Question: {input}
    """
)

retriever = st.session_state.vector.as_retriever()
document_chain = create_stuff_documents_chain(llm, prompt)
retrieval_chain = create_retrieval_chain(retriever, document_chain)

user_input = st.text_input("💬 Ask your question here:")

if user_input:
    start = time.process_time()
    response = retrieval_chain.invoke({"input": user_input})
    st.subheader("Answer:")
    st.write(response.get("answer", "⚠️ No answer generated."))
    st.caption(f"⏱ Response time: {time.process_time() - start:.2f}s")
