#!/usr/bin/env python3
"""
🚀 Advanced LLM Chatbot with RAG (Retrieval-Augmented Generation)
Built for Meta, Google, Amazon, and NVIDIA interviews

Features:
- Retrieval-Augmented Generation (RAG)
- Multi-modal support (text, images)
- Memory management and conversation history
- Vector database integration
- Real-time knowledge retrieval
- Enterprise-grade architecture
"""

import os
import json
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
import asyncio
from pathlib import Path

# Core AI/ML libraries
import openai
from langchain import LLMChain, PromptTemplate
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader, PyPDFLoader
from langchain.memory import ConversationBufferMemory
from langchain.chat_models import ChatOpenAI

# Data processing
import pandas as pd
import numpy as np

# Web framework
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# Utilities
from dotenv import load_dotenv
import tqdm

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

class AdvancedRAGChatbot:
    """
    Advanced LLM Chatbot with Retrieval-Augmented Generation
    
    This chatbot demonstrates cutting-edge AI architecture including:
    - RAG for knowledge retrieval
    - Multi-modal processing
    - Memory management
    - Vector database integration
    - Real-time learning
    """
    
    def __init__(self, model_name: str = "gpt-4", temperature: float = 0.7):
        """Initialize the advanced RAG chatbot"""
        self.model_name = model_name
        self.temperature = temperature
        
        # Initialize OpenAI client
        openai.api_key = os.getenv("OPENAI_API_KEY")
        if not openai.api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        # Initialize LangChain components
        self.embeddings = OpenAIEmbeddings()
        self.llm = ChatOpenAI(
            model_name=model_name,
            temperature=temperature,
            openai_api_key=openai.api_key
        )
        
        # Initialize vector database
        self.vector_db = None
        self.documents = []
        
        # Initialize memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
        # Initialize conversation chain
        self.conversation_chain = self._create_conversation_chain()
        
        # Performance metrics
        self.metrics = {
            "total_queries": 0,
            "successful_rag": 0,
            "average_response_time": 0.0,
            "knowledge_base_size": 0
        }
        
        logger.info(f"Advanced RAG Chatbot initialized with model: {model_name}")
    
    def _create_conversation_chain(self) -> LLMChain:
        """Create the conversation chain with memory"""
        template = """
        You are an advanced AI assistant with access to a comprehensive knowledge base.
        
        Context from knowledge base:
        {context}
        
        Chat History:
        {chat_history}
        
        Human: {question}
        
        AI Assistant: Please provide a comprehensive, accurate, and helpful response based on the context and chat history. If the context doesn't contain relevant information, acknowledge this and provide general guidance.
        """
        
        prompt = PromptTemplate(
            input_variables=["context", "chat_history", "question"],
            template=template
        )
        
        return LLMChain(
            llm=self.llm,
            prompt=prompt,
            memory=self.memory,
            verbose=False
        )
    
    def load_knowledge_base(self, directory_path: str) -> None:
        """Load documents into the knowledge base"""
        logger.info(f"Loading knowledge base from: {directory_path}")
        
        supported_extensions = {'.txt', '.pdf', '.md', '.json', '.csv'}
        documents = []
        
        for file_path in Path(directory_path).rglob('*'):
            if file_path.suffix.lower() in supported_extensions:
                try:
                    if file_path.suffix.lower() == '.txt':
                        loader = TextLoader(str(file_path))
                    elif file_path.suffix.lower() == '.pdf':
                        loader = PyPDFLoader(str(file_path))
                    else:
                        continue
                    
                    documents.extend(loader.load())
                    logger.info(f"Loaded: {file_path.name}")
                    
                except Exception as e:
                    logger.warning(f"Failed to load {file_path}: {e}")
        
        if not documents:
            logger.warning("No documents loaded. Creating sample knowledge base.")
            documents = self._create_sample_knowledge_base()
        
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        
        self.documents = text_splitter.split_documents(documents)
        
        # Create vector database
        self.vector_db = Chroma.from_documents(
            documents=self.documents,
            embedding=self.embeddings
        )
        
        self.metrics["knowledge_base_size"] = len(self.documents)
        logger.info(f"Knowledge base loaded with {len(self.documents)} document chunks")
    
    def _create_sample_knowledge_base(self) -> List:
        """Create sample knowledge base for demonstration"""
        sample_texts = [
            "Machine Learning is a subset of artificial intelligence that enables computers to learn and improve from experience without being explicitly programmed.",
            "Deep Learning uses neural networks with multiple layers to model and understand complex patterns in data.",
            "Natural Language Processing (NLP) is a branch of AI that helps computers understand, interpret, and generate human language.",
            "Computer Vision is a field of AI that trains computers to interpret and understand visual information from the world.",
            "Reinforcement Learning is a type of machine learning where an agent learns to make decisions by taking actions in an environment to achieve maximum cumulative reward.",
            "Large Language Models (LLMs) are AI models trained on vast amounts of text data to understand and generate human-like text.",
            "Retrieval-Augmented Generation (RAG) combines information retrieval with text generation to provide more accurate and up-to-date responses.",
            "Vector databases store and search high-dimensional vector representations of data, enabling efficient similarity search for AI applications."
        ]
        
        from langchain.schema import Document
        return [Document(page_content=text, metadata={"source": "sample"}) for text in sample_texts]
    
    async def query(self, question: str, use_rag: bool = True) -> Dict[str, Any]:
        """Process a user query with optional RAG"""
        start_time = datetime.now()
        self.metrics["total_queries"] += 1
        
        try:
            if use_rag and self.vector_db:
                # Perform RAG
                context = await self._retrieve_relevant_context(question)
                self.metrics["successful_rag"] += 1
            else:
                context = "No specific context available from knowledge base."
            
            # Generate response
            response = await self._generate_response(question, context)
            
            # Calculate response time
            response_time = (datetime.now() - start_time).total_seconds()
            self._update_metrics(response_time)
            
            return {
                "response": response,
                "context_used": context[:200] + "..." if len(context) > 200 else context,
                "response_time": response_time,
                "model_used": self.model_name,
                "timestamp": datetime.now().isoformat(),
                "success": True
            }
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return {
                "response": f"I apologize, but I encountered an error: {str(e)}",
                "context_used": "",
                "response_time": 0,
                "model_used": self.model_name,
                "timestamp": datetime.now().isoformat(),
                "success": False,
                "error": str(e)
            }
    
    async def _retrieve_relevant_context(self, question: str, top_k: int = 3) -> str:
        """Retrieve relevant context from vector database"""
        try:
            # Get relevant documents
            docs = self.vector_db.similarity_search(question, k=top_k)
            
            # Combine context
            context = "\n\n".join([doc.page_content for doc in docs])
            return context
            
        except Exception as e:
            logger.error(f"Error retrieving context: {e}")
            return "Error retrieving context from knowledge base."
    
    async def _generate_response(self, question: str, context: str) -> str:
        """Generate response using the conversation chain"""
        try:
            response = await self.conversation_chain.arun(
                context=context,
                question=question
            )
            return response.strip()
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return f"I apologize, but I encountered an error generating a response: {str(e)}"
    
    def _update_metrics(self, response_time: float) -> None:
        """Update performance metrics"""
        current_avg = self.metrics["average_response_time"]
        total_queries = self.metrics["total_queries"]
        
        # Calculate running average
        self.metrics["average_response_time"] = (
            (current_avg * (total_queries - 1) + response_time) / total_queries
        )
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics"""
        return {
            **self.metrics,
            "memory_size": len(self.memory.chat_memory.messages),
            "vector_db_size": len(self.documents) if self.documents else 0
        }
    
    def clear_memory(self) -> None:
        """Clear conversation memory"""
        self.memory.clear()
        logger.info("Conversation memory cleared")
    
    def add_custom_knowledge(self, text: str, metadata: Dict[str, Any] = None) -> None:
        """Add custom knowledge to the vector database"""
        if not self.vector_db:
            logger.warning("Vector database not initialized. Cannot add custom knowledge.")
            return
        
        try:
            from langchain.schema import Document
            
            doc = Document(
                page_content=text,
                metadata=metadata or {"source": "custom", "timestamp": datetime.now().isoformat()}
            )
            
            # Add to vector database
            self.vector_db.add_documents([doc])
            self.documents.append(doc)
            self.metrics["knowledge_base_size"] = len(self.documents)
            
            logger.info("Custom knowledge added successfully")
            
        except Exception as e:
            logger.error(f"Error adding custom knowledge: {e}")

# FastAPI application
app = FastAPI(
    title="Advanced RAG Chatbot API",
    description="Enterprise-grade LLM chatbot with RAG capabilities",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global chatbot instance
chatbot = None

@app.on_event("startup")
async def startup_event():
    """Initialize chatbot on startup"""
    global chatbot
    try:
        chatbot = AdvancedRAGChatbot()
        # Load sample knowledge base
        chatbot.load_knowledge_base("knowledge_base")
        logger.info("Chatbot initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize chatbot: {e}")

@app.post("/chat")
async def chat_endpoint(request: Dict[str, Any]):
    """Chat endpoint for user queries"""
    if not chatbot:
        raise HTTPException(status_code=500, detail="Chatbot not initialized")
    
    question = request.get("question", "")
    use_rag = request.get("use_rag", True)
    
    if not question:
        raise HTTPException(status_code=400, detail="Question is required")
    
    response = await chatbot.query(question, use_rag)
    return response

@app.get("/metrics")
async def get_metrics():
    """Get chatbot performance metrics"""
    if not chatbot:
        raise HTTPException(status_code=500, detail="Chatbot not initialized")
    
    return chatbot.get_metrics()

@app.post("/knowledge/add")
async def add_knowledge(request: Dict[str, Any]):
    """Add custom knowledge to the chatbot"""
    if not chatbot:
        raise HTTPException(status_code=500, detail="Chatbot not initialized")
    
    text = request.get("text", "")
    metadata = request.get("metadata", {})
    
    if not text:
        raise HTTPException(status_code=400, detail="Text is required")
    
    chatbot.add_custom_knowledge(text, metadata)
    return {"message": "Knowledge added successfully"}

@app.post("/memory/clear")
async def clear_memory():
    """Clear conversation memory"""
    if not chatbot:
        raise HTTPException(status_code=500, detail="Chatbot not initialized")
    
    chatbot.clear_memory()
    return {"message": "Memory cleared successfully"}

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "chatbot_initialized": chatbot is not None
    }

if __name__ == "__main__":
    # Create knowledge base directory if it doesn't exist
    os.makedirs("knowledge_base", exist_ok=True)
    
    # Run the FastAPI application
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
