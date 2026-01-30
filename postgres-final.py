import uuid

from langchain_core.messages import SystemMessage, AIMessage, HumanMessage
from langchain_postgres import PostgresChatMessageHistory
import psycopg

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from fastapi import FastAPI
from typing import Dict,List,Any


# for vector search

import os
from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate


# Load environment variables
load_dotenv()

llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")


# or your database name if different

import os

# Construct connection string
CONN_STR = os.getenv(
    "DATABASE_URL",
    f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)
from dotenv import load_dotenv
load_dotenv()
# llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")
# Establish a synchronous connection to the database
# (or use psycopg.AsyncConnection for async)
sync_connection = psycopg.connect(CONN_STR)

# Create the table schema (only needs to be done once)
table_name = "chat_history"
PostgresChatMessageHistory.create_tables(sync_connection, table_name)

# Session ID will be managed per request

app = FastAPI()

# Store active chat histories
active_chats: Dict[str, PostgresChatMessageHistory] = {}

def get_chat_history(session_id: str) -> PostgresChatMessageHistory:
    """Get or create chat history for a session"""
    if session_id not in active_chats:
        active_chats[session_id] = PostgresChatMessageHistory(
            table_name,
            session_id,
            sync_connection=sync_connection
        )
    return active_chats[session_id]

from pydantic import BaseModel

class ChatRequest(BaseModel):
    user_query: str

def get_rag_chain(index_name):
    # --- PHASE 3: RETRIEVAL & GENERATION ---
    # Initialize Google Embeddings (Gemini)
    # embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    
    # Connect to existing Pinecone index
    vectorstore = PineconeVectorStore.from_existing_index(
        index_name=index_name,
        embedding=embeddings
    )

    # Setup LLM
    # llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)
    llm = ChatGroq(model="llama-3.1-8b-instant",api_key=os.getenv("GROQ_API_KEY"))

    # Define a clean Prompt Template
    template = """
    You are an expert assistant. Use the following context to answer the user's question.
    If you don't know the answer based on the context, say you don't know.
    
    Context: {context}
    
    Question: {question}
    
    Helpful Answer:"""
    
    custom_prompt = PromptTemplate.from_template(template)

    # Build the RAG Chain
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | custom_prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful query rewriter. Your task is to rephrase the user's current query to be more explicit by incorporating relevant context from the chat history.
    
    Rewrite rules:
    1. Replace pronouns with actual entities from chat history
    3. Keep it concise and clear
    4. Return original if no changes needed
    5. If already clear, return as is
    6. Rephrase the initial query to be in the question format not changing the meaning of the initial query keeping the context of the conversation
    7. Do not add any additional information or context to the query
    
    Only return the rewritten query, nothing else.
    
    Chat History (most recent first):
    {chat_history}
    
    Current Query: {query}
    
    Rewritten Query:""")
])

async def rewrite_query(query: str, chat_history: List[Any], llm) -> str:
    """Rewrite the query using context from chat history if needed."""
    if not chat_history:
        return query
        
    # Get the last 5 messages and format them
    formatted_history = "\n".join(
        f"{'User' if isinstance(msg, HumanMessage) else 'Assistant'}: {msg.content}"
        for msg in chat_history[-5:]
    )
    
    # Create and run the chain
    chain = REWRITE_PROMPT | llm | StrOutputParser()
    
    try:
        rewritten = await chain.ainvoke({
            "chat_history": formatted_history,
            "query": query
        })
        return rewritten.strip('\"\' ')
    except Exception as e:
        print(f"Error rewriting query: {e}")
        return query

# async def test_query_rewriter():
#     # Initialize LLM
#     llm = ChatGroq(
#         model="llama-3.1-8b-instant",
#         api_key=os.getenv("GROQ_API_KEY")
#     )
    
#     # Sample chat history
#     # chat_history = [
#     #     HumanMessage(content="Who is Elias?"),
#     #     AIMessage(content="Elias Thorne is the main character in the given context. He is a captain of a spaceship called the Aethelgard and is the one who sent the last transmission in the story.")
#     # ]
    
#     # Test query that references previous context
#     test_query = "Where is she travelling?"
    
#     print("\n=== Testing Query Rewriter ===")
#     print(f"Original query: {test_query}")
    
#     # Get rewritten query
#     rewritten = await rewrite_query(test_query, chat_history, llm)
#     print(f"Rewritten query: {rewritten}")

@app.post("/chat")
async def chat(chat_request: ChatRequest, session_id: str):

    INDEX_NAME = "my-vector-db"
    """Handle chat messages with session support"""
    try:
        # Get or create chat history for this session
        chat_history = get_chat_history(session_id)
        
        # Add user message to history
        

        chain = get_rag_chain(INDEX_NAME)
        
        # Get AI response
        # response = await llm.ainvoke(chat_history.messages)
        
        llm=ChatGroq(model="llama-3.1-8b-instant",api_key=os.getenv("GROQ_API_KEY"))
        
        rewritten_query = await rewrite_query(chat_request.user_query, chat_history.messages, llm)
        print("Rewritten query: ", rewritten_query)
        chat_history.add_message(HumanMessage(content=rewritten_query))

        response = chain.invoke(rewritten_query)
        
        # Add AI response to history
        chat_history.add_message(AIMessage(content=response))
        
        return response
        
    except Exception as e:
        return f"Error processing your request: {str(e)}"

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
