from langchain_community.document_loaders import WebBaseLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.tools import WikipediaQueryRun, ArxivQueryRun
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper
from langchain.tools.retriever import create_retriever_tool
from langchain.agents import create_openai_tools_agent, AgentExecutor
from langchain.prompts import ChatPromptTemplate
from langchain_groq import GroqChat
from langchain import hub
import time
from dotenv import load_dotenv
import streamlit as st
import os

load_dotenv()

groq_api_key = os.environ("GROQ_API_KEY")

if "vector" not in st.session_state:
    st.session_state.embeddings = GoogleGenerativeAIEmbeddings(api_key=groq_api_key)
    st.session_state.loader = WebBaseLoader("https://docs/smith.langchain.com/")
    st.session_state.docs = st.session_state.loader.load()
    st.session_state.text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200
    )
    st.session_state.final_doc = st.session_state.text_splitter.split_documents(
        st.session_state.docs
    )
    st.session_state.vector = FAISS.from_documents(
        st.session_state.final_doc, st.session_state.embeddings
    )

st.title("GROQ Inferencing based Chatbot")
llm = GroqChat(groq_api_key=groq_api_key, model="Gemma--7b-It")
prompt = ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.
    Please provide the most accurate response based on the question
    <context>
        {context}
    <context>
    Questions: {input}
    """
)
document_chain = hub.load(
    "langchain/document_transformers/chain", llm=llm, prompt=prompt
)
retriever = st.session_state.vector.as_retriever()
retrieval_chain = create_retriever_tool(
    retriever=retriever, return_source_documents=True, chain=document_chain
)
prompt = st.text_input("Input your question here")

if prompt:
    start = time.process_time()
    response = retrieval_chain.invoke({"input": prompt})
    print("Response time:", time.process_time() - start)
    st.write(response["answer"])
