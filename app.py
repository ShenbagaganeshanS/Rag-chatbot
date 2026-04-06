import os
import re
import streamlit as st

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq



st.set_page_config(page_title="RAG Chatbot", layout="wide")

st.title("📚 Enterprise RAG Chatbot")



if "messages" not in st.session_state:
    st.session_state.messages = []



@st.cache_resource
def load_documents():
    data_path = "data"
    all_docs = []

    for file in os.listdir(data_path):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(data_path, file))
            all_docs.extend(loader.load())

    return all_docs


all_docs = load_documents()



def clean_qa_text(text):
    text = re.sub(r'Q\d+:\s*', '', text)
    text = re.sub(r'A\d+:\s*', 'Answer: ', text)
    return text.strip()


def split_into_qa_chunks(docs):
    chunks = []

    for doc in docs:
        text = doc.page_content
        blocks = re.split(r'\n\s*\n', text)

        i = 0
        while i < len(blocks):
            block = blocks[i].strip()

            if re.match(r'^Q\d+:', block):
                if re.search(r'\nA\d+:', block):
                    chunks.append(Document(page_content=clean_qa_text(block), metadata=doc.metadata))
                    i += 1

                elif i + 1 < len(blocks) and re.match(r'^A\d+:', blocks[i+1].strip()):
                    combined = block + "\n" + blocks[i+1].strip()
                    chunks.append(Document(page_content=clean_qa_text(combined), metadata=doc.metadata))
                    i += 2

                else:
                    chunks.append(Document(page_content=clean_qa_text(block), metadata=doc.metadata))
                    i += 1

            elif re.match(r'^A\d+:', block):
                if chunks:
                    chunks[-1] = Document(
                        page_content=chunks[-1].page_content + "\n" + clean_qa_text(block),
                        metadata=doc.metadata
                    )
                i += 1

            else:
                if len(block) > 5:
                    chunks.append(Document(page_content=block, metadata=doc.metadata))
                i += 1

    return chunks



@st.cache_resource
def create_vectorstore(docs):
    texts = split_into_qa_chunks(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )

    db = FAISS.from_documents(texts, embeddings)
    return db


db = create_vectorstore(all_docs)



SYNONYMS = {
    "medical leave": "sick leave",
    "medical": "sick leave",
    "sick day": "sick leave",
    "ill leave": "sick leave",
    "annual leave": "earned leave",
    "privilege leave": "earned leave",
    " ml ": "medical leave",
    " pl ": "earned leave",
    " cl ": "casual leave",
    " sl ": "sick leave",
    "unpaid leave": "loss of pay",
    "lop": "loss of pay",
}


def normalize_query(q: str) -> str:
    q_lower = q.lower()
    for phrase, replacement in SYNONYMS.items():
        if phrase in q_lower:
            q_lower = q_lower.replace(phrase, replacement)
    return q_lower



llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    groq_api_key="YOUR API KEY HERE"
)



prompt_template = """You are a strict HR assistant.

Answer ONLY using the given context.
Do NOT use outside knowledge.

Context:
{context}

Question:
{question}

Rules:
- If answer is present → respond in a clear, natural sentence
- Do NOT copy raw text directly
- Do NOT list Q/A pairs
- If answer is NOT present → say exactly: "I don't know"

Answer:"""


PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)



retriever = db.as_retriever(search_kwargs={"k": 3})


def format_docs(docs):
    return "\n".join(f"- {doc.page_content}" for doc in docs)


def get_context(q):
    normalized = normalize_query(q)
    docs = retriever.invoke(normalized)
    return format_docs(docs)



rag_chain = (
    {
        "context": RunnableLambda(get_context),
        "question": RunnablePassthrough()
    }
    | PROMPT
    | llm
    | StrOutputParser()
)



if "theme" not in st.session_state:
    st.session_state.theme = "dark"

theme = st.sidebar.toggle("🌙 Dark Mode", value=True)

if theme:
    bg = "#0E1117"
    bot_bg = "#2D2D2D"
    user_bg = "#1F6FEB"
    text_color = "#E6EDF3"
else:
    bg = "#FFFFFF"
    bot_bg = "#F1F0F0"
    user_bg = "#DCF8C6"
    text_color = "#000000"


st.markdown(f"""
<style>
body, .stApp {{
    background-color: {bg};
    color: {text_color};
}}

.chat-bubble-user {{
    background-color: {user_bg};
    color: white;
    padding: 10px 15px;
    border-radius: 12px;
    margin: 8px 0;
    text-align: right;
    width: fit-content;
    margin-left: auto;
}}

.chat-bubble-bot {{
    background-color: {bot_bg};
    color: {text_color};
    padding: 10px 15px;
    border-radius: 12px;
    margin: 8px 0;
    text-align: left;
    width: fit-content;
    margin-right: auto;
}}
</style>
""", unsafe_allow_html=True)



if "chat_sessions" not in st.session_state:
    st.session_state.chat_sessions = {"Chat 1": []}
    st.session_state.current_chat = "Chat 1"

st.sidebar.title("💬 Chats")

if st.sidebar.button("➕ New Chat"):
    new_name = f"Chat {len(st.session_state.chat_sessions) + 1}"
    st.session_state.chat_sessions[new_name] = []
    st.session_state.current_chat = new_name

# Select chat
selected_chat = st.sidebar.selectbox(
    "Select Chat",
    list(st.session_state.chat_sessions.keys()),
    index=list(st.session_state.chat_sessions.keys()).index(st.session_state.current_chat)
)

st.session_state.current_chat = selected_chat

messages = st.session_state.chat_sessions[selected_chat]



st.title("🤖 HR Assistant")
st.caption("Ask questions from company documents")



for msg in messages:
    if msg["role"] == "user":
        st.markdown(
            f'<div class="chat-bubble-user">🧑 {msg["content"]}</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="chat-bubble-bot">👩‍💼 {msg["content"]}</div>',
            unsafe_allow_html=True
        )



user_input = st.chat_input("Ask something...")

if user_input:
    messages.append({"role": "user", "content": user_input})

    st.markdown(
        f'<div class="chat-bubble-user">🧑 {user_input}</div>',
        unsafe_allow_html=True
    )


    with st.spinner("Thinking..."):
        raw_answer = rag_chain.invoke(user_input)

    clean_answer = (
        raw_answer.split("Answer:")[-1].strip()
        if "Answer:" in raw_answer
        else raw_answer.strip()
    )

    placeholder = st.empty()
    typed_text = ""

    for char in clean_answer:
        typed_text += char
        placeholder.markdown(
            f'<div class="chat-bubble-bot">👩‍💼 {typed_text}</div>',
            unsafe_allow_html=True
        )

    messages.append({"role": "assistant", "content": clean_answer})