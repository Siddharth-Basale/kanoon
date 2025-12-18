"""
FastAPI Application for Supreme Court Legal Assistant
Professional API with authentication, validation, and chatbot integration
"""

import os
import time
import jwt
import hashlib
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends, status, Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
from dotenv import load_dotenv

# Import chatbot functionality
from chatbot_langchain import (
    ChatSession,
    run_query_pipeline,
    retrieve_chunks,
    classify_query,
    rewrite_query_for_search,
    GraphState,
    create_legal_assistant_graph,
    HumanMessage,
    AIMessage,
    MemorySaver
)

# Load environment variables
load_dotenv()

# ---------------- CONFIGURATION ----------------
SECRET_KEY = os.getenv("SECRET_KEY", "your-secret-key-change-in-production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24  # 24 hours

# Default admin credentials (should be changed in production)
DEFAULT_ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
DEFAULT_ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")

# API Configuration
API_TITLE = "Supreme Court Legal Assistant API"
API_VERSION = "1.0.0"
API_DESCRIPTION = """
Professional API for Supreme Court of India Legal Assistant.

## Features
- JWT-based authentication
- Legal query processing with LangChain/LangGraph
- Vector database search with detailed chunk metadata
- Session management
- Comprehensive error handling
"""

# ---------------- SECURITY ----------------
security = HTTPBearer()

# ---------------- PYDANTIC MODELS ----------------
class LoginRequest(BaseModel):
    """Login request model"""
    username: str = Field(..., min_length=1, max_length=100, description="Username")
    password: str = Field(..., min_length=1, description="Password")

class TokenResponse(BaseModel):
    """Token response model"""
    access_token: str
    token_type: str = "bearer"
    expires_in: int

class ChatRequest(BaseModel):
    """Chat request model"""
    query: str = Field(..., min_length=1, max_length=5000, description="User query")
    session_id: Optional[str] = Field(None, description="Session ID for conversation continuity")
    
    @validator('query')
    def validate_query(cls, v):
        if not v.strip():
            raise ValueError("Query cannot be empty")
        return v.strip()

class ChunkMetadata(BaseModel):
    """Chunk metadata model"""
    case_number: int = Field(..., description="Case number in retrieval order")
    file: str = Field(..., description="Source file name")
    year: Optional[str] = Field(None, description="Year of judgment")
    chunk_index: Optional[int] = Field(None, description="Chunk index in file")
    text: str = Field(..., description="Chunk text content")
    similarity_score: float = Field(..., description="Similarity score (0-1)")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")

class QueryClassificationResponse(BaseModel):
    """Query classification response"""
    requires_vector_search: bool
    query_type: str
    reasoning: str

class ChatResponse(BaseModel):
    """Chat response model"""
    answer: str = Field(..., description="Generated answer")
    session_id: str = Field(..., description="Session ID")
    requires_vector_search: bool = Field(..., description="Whether vector search was used")
    query_classification: Optional[QueryClassificationResponse] = Field(None, description="Query classification")
    chunks: List[ChunkMetadata] = Field(default_factory=list, description="Retrieved chunks with metadata")
    top_similarity_score: Optional[float] = Field(None, description="Top similarity score")
    processing_time: float = Field(..., description="Processing time in seconds")

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    version: str
    timestamp: str

class ErrorResponse(BaseModel):
    """Error response model"""
    error: str
    detail: Optional[str] = None
    status_code: int

# ---------------- AUTHENTICATION ----------------
def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Create JWT access token"""
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    
    to_encode.update({"exp": expire, "iat": datetime.utcnow()})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

def verify_token(credentials: HTTPAuthorizationCredentials = Security(security)) -> dict:
    """Verify JWT token"""
    try:
        token = credentials.credentials
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except jwt.JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify password hash"""
    return hashlib.sha256(plain_password.encode()).hexdigest() == hashed_password

def get_password_hash(password: str) -> str:
    """Hash password"""
    return hashlib.sha256(password.encode()).hexdigest()

# Simple in-memory user store (use database in production)
users_db = {
    DEFAULT_ADMIN_USERNAME: {
        "username": DEFAULT_ADMIN_USERNAME,
        "hashed_password": get_password_hash(DEFAULT_ADMIN_PASSWORD),
        "disabled": False
    }
}

# ---------------- LIFESPAN EVENTS ----------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown"""
    # Startup
    print("🚀 Starting Supreme Court Legal Assistant API...")
    print(f"✅ API Version: {API_VERSION}")
    print(f"✅ Admin username: {DEFAULT_ADMIN_USERNAME}")
    yield
    # Shutdown
    print("👋 Shutting down API...")

# ---------------- FASTAPI APP ----------------
app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=API_DESCRIPTION,
    lifespan=lifespan
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- ROUTES ----------------
@app.post("/api/v1/auth/login", response_model=TokenResponse, tags=["Authentication"])
async def login(login_data: LoginRequest):
    """
    Authenticate user and return JWT token
    
    Default credentials:
    - Username: admin
    - Password: 12345678
    """
    user = users_db.get(login_data.username)
    
    if not user or not verify_password(login_data.password, user["hashed_password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    if user.get("disabled"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is disabled"
        )
    
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": login_data.username},
        expires_delta=access_token_expires
    )
    
    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        expires_in=ACCESS_TOKEN_EXPIRE_MINUTES * 60
    )

@app.get("/api/v1/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        version=API_VERSION,
        timestamp=datetime.utcnow().isoformat()
    )

@app.post("/api/v1/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(
    request: ChatRequest,
    token_data: dict = Depends(verify_token)
):
    """
    Process legal query and return answer with chunks metadata
    
    Requires authentication via JWT token.
    Returns comprehensive response including:
    - Generated answer
    - Retrieved chunks with full metadata
    - Query classification
    - Similarity scores
    """
    start_time = time.time()
    
    try:
        # Get or create session
        session = ChatSession(session_id=request.session_id)
        
        # Get conversation history
        history = session.get_history_messages()
        
        # Classify query
        classification = classify_query(request.query, history)
        
        # Prepare chunks list
        chunks_data = []
        top_score = None
        requires_vec = False
        
        if classification.requires_vector_search:
            requires_vec = True
            
            # Rewrite query for better search
            search_query = rewrite_query_for_search(request.query, history)
            
            # Retrieve chunks
            chunks, top_score = retrieve_chunks(search_query)
            
            # Format chunks with metadata
            if chunks:
                for i, chunk in enumerate(chunks, 1):
                    chunk_metadata = ChunkMetadata(
                        case_number=i,
                        file=chunk.get('file', 'N/A'),
                        year=str(chunk.get('year', 'N/A')) if chunk.get('year') else None,
                        chunk_index=chunk.get('chunk_index'),
                        text=chunk.get('text', ''),
                        similarity_score=float(chunk.get('similarity_score', 0.0)),
                        metadata={
                            k: v for k, v in chunk.items() 
                            if k not in ['file', 'year', 'chunk_index', 'text', 'similarity_score']
                        }
                    )
                    chunks_data.append(chunk_metadata)
        
        # Run query pipeline
        answer = run_query_pipeline(request.query, session)
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Close session
        session.close()
        
        return ChatResponse(
            answer=answer,
            session_id=session.session_id,
            requires_vector_search=requires_vec,
            query_classification=QueryClassificationResponse(
                requires_vector_search=classification.requires_vector_search,
                query_type=classification.query_type,
                reasoning=classification.reasoning
            ) if classification else None,
            chunks=chunks_data,
            top_similarity_score=top_score,
            processing_time=round(processing_time, 3)
        )
    
    except Exception as e:
        import traceback
        error_detail = str(e)
        traceback.print_exc()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {error_detail}"
        )

@app.get("/api/v1/sessions/{session_id}/history", tags=["Sessions"])
async def get_session_history(
    session_id: str,
    limit: int = 20,
    token_data: dict = Depends(verify_token)
):
    """
    Get conversation history for a session
    
    Requires authentication via JWT token.
    """
    try:
        session = ChatSession(session_id=session_id)
        history = session.get_history_messages(limit=limit)
        session.close()
        
        messages = []
        for msg in history:
            if isinstance(msg, HumanMessage):
                messages.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                messages.append({"role": "assistant", "content": msg.content})
        
        return {
            "session_id": session_id,
            "messages": messages,
            "count": len(messages)
        }
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving session history: {str(e)}"
        )

@app.delete("/api/v1/sessions/{session_id}", tags=["Sessions"])
async def delete_session(
    session_id: str,
    token_data: dict = Depends(verify_token)
):
    """
    Delete a session and its history
    
    Requires authentication via JWT token.
    """
    try:
        import sqlite3
        from chatbot_langchain import DB_PATH
        
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        # Delete messages
        cursor.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        
        # Delete session
        cursor.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        
        conn.commit()
        deleted_messages = cursor.rowcount
        conn.close()
        
        return {
            "session_id": session_id,
            "deleted": True,
            "messages_deleted": deleted_messages
        }
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error deleting session: {str(e)}"
        )

# ---------------- ERROR HANDLERS ----------------
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException):
    """Custom HTTP exception handler"""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            status_code=exc.status_code
        ).dict()
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc: Exception):
    """General exception handler"""
    import traceback
    traceback.print_exc()
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="Internal server error",
            detail=str(exc),
            status_code=500
        ).dict()
    )

# ---------------- ROOT ENDPOINT ----------------
@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information"""
    return {
        "name": API_TITLE,
        "version": API_VERSION,
        "status": "running",
        "docs": "/docs",
        "health": "/api/v1/health"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

