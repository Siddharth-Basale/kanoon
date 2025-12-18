"""
Professional Supreme Court Legal Assistant
Built with LangChain and LangGraph for improved accuracy and routing
"""

import json
import os
import sqlite3
import uuid
from typing import List, Dict, Any, Optional, TypedDict, Annotated
from dotenv import load_dotenv

import faiss
import numpy as np
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

# ---------------- CONFIG ----------------
load_dotenv()

FAISS_INDEX = "static/supreme_court.faiss"
METADATA_FILE = "static/metadata.json"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5
RERANK_K = 10
DB_PATH = "chat_sessions.db"
SCORE_THRESHOLD = 0.45
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise RuntimeError("❌ OPENAI_API_KEY not found in .env file")
# ----------------------------------------

print("📂 Loading FAISS index & metadata...")
index = faiss.read_index(FAISS_INDEX)

# Load metadata in chunks to handle large files
metadata = []
try:
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        # Read file in chunks
        content = f.read()
        metadata = json.loads(content)
except Exception as e:
    print(f"⚠️ Error loading metadata: {e}")
    metadata = []

print(f"✅ Loaded FAISS index with {index.ntotal} vectors and metadata for {len(metadata)} chunks.")

# Initialize embeddings
print("⚡ Loading embedding models...")
embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.1,
    api_key=OPENAI_API_KEY
)

# Router LLM for better decision making
router_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=OPENAI_API_KEY
)

# ---------------- DATABASE ----------------
def init_database():
    """Initialize SQLite database for chat sessions"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        last_accessed TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT,
        role TEXT,
        content TEXT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        requires_vector_db BOOLEAN,
        FOREIGN KEY (session_id) REFERENCES sessions (session_id))''')
    conn.commit()
    conn.close()

init_database()

# ---------------- STATE MANAGEMENT ----------------
class GraphState(TypedDict):
    """State for LangGraph workflow"""
    messages: Annotated[List[BaseMessage], add_messages]
    session_id: str
    requires_vector_search: bool
    search_query: Optional[str]
    retrieved_chunks: List[Dict[str, Any]]
    top_score: float

# ---------------- VECTOR SEARCH ----------------
def retrieve_chunks(query: str, k: int = TOP_K, rerank_k: int = RERANK_K) -> tuple[List[Dict[str, Any]], float]:
    """
    Retrieve and rerank chunks from FAISS index
    Returns: (list of chunks, top_score)
    
    Note: FAISS index is assumed to use InnerProduct metric with normalized embeddings.
    The returned values are cosine similarities (higher is better, range typically -1 to 1).
    """
    try:
        # Encode query (embeddings model should normalize by default for cosine similarity)
        query_embedding = embeddings.embed_query(query)
        query_vector = np.array([query_embedding], dtype="float32")
        
        # Normalize for cosine similarity (matching original implementation)
        faiss.normalize_L2(query_vector)
        
        # Search in FAISS
        # For InnerProduct index with normalized vectors: returns cosine similarity directly
        # For L2 index: returns squared L2 distance (lower is better)
        distances, indices = index.search(query_vector, rerank_k)
        
        # Get index type to determine how to interpret distances
        index_type = type(index).__name__
        
        candidates = []
        for idx, dist in zip(indices[0], distances[0]):
            if 0 <= idx < len(metadata):
                chunk = metadata[idx].copy()
                
                # Convert distance to similarity score
                # For InnerProduct: dist is already similarity (higher is better)
                # For L2: convert distance to similarity (lower dist = higher sim)
                if 'InnerProduct' in index_type or 'IndexFlatIP' in index_type:
                    # Already a similarity score (cosine similarity)
                    similarity = float(dist)
                else:
                    # L2 distance: convert to similarity (normalize to 0-1 range)
                    # Using exponential decay: sim = exp(-dist/scale)
                    similarity = max(0.0, float(np.exp(-dist / 10.0)))
                
                chunk['similarity_score'] = similarity
                candidates.append(chunk)
        
        # Sort by similarity score (higher is better)
        candidates.sort(key=lambda x: x['similarity_score'], reverse=True)
        
        if not candidates:
            return [], 0.0
        
        top_score = candidates[0]['similarity_score']
        top_k = candidates[:k]
        
        return top_k, top_score
    except Exception as e:
        print(f"❌ Error in retrieval: {e}")
        import traceback
        traceback.print_exc()
        return [], 0.0

# ---------------- QUERY ROUTING ----------------
class QueryClassification(BaseModel):
    """Structured output for query classification"""
    requires_vector_search: bool = Field(
        description="Whether this query requires searching the legal database"
    )
    reasoning: str = Field(
        description="Brief explanation for the decision"
    )
    query_type: str = Field(
        description="Type of query: 'legal_research', 'general_legal', 'meta', 'greeting', 'other'"
    )

def classify_query(query: str, history: List[BaseMessage]) -> QueryClassification:
    """
    Use LLM to intelligently classify if query requires vector search
    This is more accurate than keyword matching
    """
    # Legal keywords for quick filtering
    LEGAL_KEYWORDS = [
        "law", "legal", "court", "judgment", "case", "fir", "ipc", "crpc",
        "article", "constitution", "act", "statute", "section", "petition",
        "appeal", "writ", "bail", "conviction", "acquittal", "sentence",
        "supreme court", "high court", "judge", "bench", "verdict"
    ]
    
    query_lower = query.lower()
    
    # Quick check: if contains legal keywords, likely needs search
    has_legal_keywords = any(kw in query_lower for kw in LEGAL_KEYWORDS)
    
    # Meta questions (very short, clarification questions)
    meta_indicators = ["why", "how", "what", "explain", "tell me about"]
    is_meta = len(query.split()) <= 3 and any(ind in query_lower for ind in meta_indicators)
    
    # Greetings
    greetings = ["hello", "hi", "hey", "good morning", "good afternoon", "good evening"]
    is_greeting = any(g in query_lower for g in greetings) and len(query.split()) <= 5
    
    # Build history context
    history_text = ""
    if history:
        recent = history[-5:]  # Last 5 messages
        for msg in recent:
            if isinstance(msg, HumanMessage):
                history_text += f"User: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                history_text += f"Assistant: {msg.content}\n"
    
    # Use LLM for intelligent classification
    classification_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert legal assistant classifier. Analyze queries to determine if they require searching a database of Supreme Court of India judgments.

A query REQUIRES vector search if:
- It asks about specific legal cases, judgments, or precedents
- It requests information about laws, acts, sections, or legal provisions
- It asks for legal analysis, interpretation, or application of law
- It references specific court cases, parties, or legal concepts
- It's a follow-up question about previously discussed legal topics

A query does NOT require vector search if:
- It's a greeting or casual conversation
- It's a meta question about the system itself ("how do you work?", "what can you do?")
- It's a very general question without legal specifics
- It's asking about the assistant's capabilities

Return your classification with reasoning."""),
        ("human", """Query: {query}

Conversation History:
{history}

Quick indicators:
- Contains legal keywords: {has_keywords}
- Is meta question: {is_meta}
- Is greeting: {is_greeting}

Classify this query.""")
    ])
    
    structured_llm = router_llm.with_structured_output(QueryClassification)
    
    try:
        result = structured_llm.invoke(classification_prompt.format_messages(
            query=query,
            history=history_text or "No previous conversation",
            has_keywords=has_legal_keywords,
            is_meta=is_meta,
            is_greeting=is_greeting
        ))
        return result
    except Exception as e:
        print(f"⚠️ Error in classification, using fallback: {e}")
        # Fallback logic
        if has_legal_keywords and not is_greeting and not is_meta:
            return QueryClassification(
                requires_vector_search=True,
                reasoning="Contains legal keywords",
                query_type="legal_research"
            )
        return QueryClassification(
            requires_vector_search=False,
            reasoning="No clear legal research need",
            query_type="other"
        )

# ---------------- QUERY REWRITING ----------------
def rewrite_query_for_search(query: str, history: List[BaseMessage]) -> str:
    """
    Expand/rewrite query for better retrieval using LLM
    """
    history_text = ""
    for msg in history[-3:]:
        if isinstance(msg, HumanMessage):
            history_text += f"User: {msg.content}\n"
        elif isinstance(msg, AIMessage):
            history_text += f"Assistant: {msg.content}\n"
    
    rewrite_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a legal research query optimizer. Expand queries into detailed, comprehensive search queries for Supreme Court of India judgments database.

The expanded query should:
- Include relevant legal terms, concepts, and keywords
- Be specific enough to retrieve relevant judgments
- Maintain the original intent while adding context
- Focus on Indian legal framework and Supreme Court precedents

Return ONLY the expanded query, nothing else."""),
        ("human", """Conversation context:
{history}

Original query: {query}

Expanded query:""")
    ])
    
    chain = rewrite_prompt | llm | StrOutputParser()
    
    try:
        expanded = chain.invoke({
            "query": query,
            "history": history_text or "No previous conversation"
        })
        return expanded.strip()
    except Exception as e:
        print(f"⚠️ Error in query rewriting: {e}")
        return query

# ---------------- ANSWER GENERATION ----------------
def build_legal_context(query: str, chunks: List[Dict[str, Any]], history: List[BaseMessage]) -> str:
    """Build context for legal answer generation"""
    context = "You are an expert Indian legal assistant specializing in Supreme Court of India judgments.\n\n"
    
    # Add conversation summary
    if history:
        context += "Recent conversation:\n"
        for msg in history[-3:]:
            if isinstance(msg, HumanMessage):
                context += f"User: {msg.content}\n"
            elif isinstance(msg, AIMessage):
                context += f"Assistant: {msg.content}\n"
        context += "\n"
    
    # Add retrieved judgments
    context += "=== RETRIEVED SUPREME COURT JUDGMENTS ===\n"
    context += "These chunks contain relevant information from Supreme Court of India judgments.\n"
    context += "Use this information to answer the user's query. Cite sources using [Case X] format.\n\n"
    
    for i, chunk in enumerate(chunks, 1):
        context += f"\n--- [Case {i} | File: {chunk.get('file', 'N/A')} | Year: {chunk.get('year', 'N/A')} | Chunk {chunk.get('chunk_index', 'N/A')}] ---\n"
        context += f"{chunk.get('text', '')}\n"
    
    context += f"\n=== END OF RETRIEVED JUDGMENTS ===\n\n"
    context += f"User Query: {query}\n\n"
    
    return context

def generate_answer_with_context(query: str, chunks: List[Dict[str, Any]], history: List[BaseMessage], top_score: float) -> str:
    """Generate answer using retrieved context"""
    if not chunks:
        return "I couldn't find any relevant judgments in the database for your query. Please try rephrasing your question or providing more specific details."
    
    # Note if score is low (but don't be too discouraging)
    warning = ""
    if top_score < SCORE_THRESHOLD:
        warning = f"Note: The retrieved judgments have moderate relevance (similarity score: {top_score:.2f}). Please use the available information to provide the best answer possible.\n\n"
    
    context = build_legal_context(query, chunks, history)
    
    # Create balanced instructions
    instructions = """INSTRUCTIONS FOR ANSWERING:

1. PRIMARY SOURCE: Use the information provided in the "=== RETRIEVED SUPREME COURT JUDGMENTS ===" section as your primary source. These chunks contain relevant legal information from Supreme Court judgments.

2. CITATIONS: When referencing specific information from the chunks, cite the source using [Case X] format where X is the case number (e.g., [Case 1], [Case 2]). This helps users verify the information.

3. ANSWERING APPROACH:
   - If the chunks contain relevant information that addresses the query, provide a comprehensive answer using that information
   - Synthesize information from multiple chunks when relevant
   - You can infer connections and draw conclusions from the provided chunks
   - If chunks provide partial information, answer what you can and note any limitations

4. WHEN INFORMATION IS LIMITED:
   - If the chunks contain some relevant information but not everything needed, provide the available information and note what additional details might be helpful
   - Only state "insufficient information" if the chunks are completely unrelated or contain no relevant information at all
   - Try to provide value even with partial information

5. ANSWER STRUCTURE:
   - Provide a clear, helpful answer based on the retrieved chunks
   - Cite sources using [Case X] for specific facts or quotes
   - If information is partial, acknowledge it but still provide what's available
   - Be informative and helpful

6. EXAMPLE OF GOOD ANSWER:
   "Based on the retrieved Supreme Court judgments:
   [Case 1] addresses this issue by stating that... [Case 2] further elaborates that... 
   While the available chunks provide insights on [topic], additional details about [specific aspect] may require further research."

Remember: Your goal is to be helpful and informative using the retrieved chunks. Provide the best answer possible with the available information."""

    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert Indian legal assistant specializing in Supreme Court of India judgments. Your role is to provide helpful, accurate answers based on the retrieved judgment chunks.

GUIDELINES:
- Use the retrieved chunks as your primary source of information
- Cite sources using [Case X] format when referencing specific information
- Synthesize information from multiple chunks when relevant
- Provide comprehensive answers when the chunks contain relevant information
- Only indicate insufficient information if chunks are completely unrelated to the query
- Be helpful and informative, even with partial information

{instructions}"""),
        ("human", "{context}")
    ])
    
    chain = answer_prompt | llm | StrOutputParser()
    
    try:
        answer = chain.invoke({
            "context": warning + context,
            "instructions": instructions
        })
        return answer
    except Exception as e:
        print(f"❌ Error generating answer: {e}")
        return "I encountered an error while generating the answer. Please try again."

def generate_general_answer(query: str, history: List[BaseMessage]) -> str:
    """Generate answer for non-legal queries"""
    history_text = ""
    for msg in history[-3:]:
        if isinstance(msg, HumanMessage):
            history_text += f"User: {msg.content}\n"
        elif isinstance(msg, AIMessage):
            history_text += f"Assistant: {msg.content}\n"
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful legal assistant specialized in Indian law. 
        - For legal questions, provide general guidance but note that specific case law requires database search.
        - For non-legal questions, politely redirect to legal topics.
        - Be professional and courteous."""),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{query}")
    ])
    
    messages = []
    if history_text:
        # Add recent history
        for msg in history[-3:]:
            messages.append(msg)
    
    chain = prompt | llm | StrOutputParser()
    
    try:
        answer = chain.invoke({
            "query": query,
            "history": messages
        })
        return answer
    except Exception as e:
        print(f"❌ Error generating general answer: {e}")
        return "I'm here to help with legal questions. Could you please rephrase your question?"

# ---------------- LANGGRAPH NODES ----------------
def should_search_vector_db(state: GraphState) -> GraphState:
    """Node: Classify if query requires vector search"""
    messages = state["messages"]
    last_message = messages[-1]
    
    if isinstance(last_message, HumanMessage):
        query = last_message.content
        history = messages[:-1]  # All messages except the current one
        
        classification = classify_query(query, history)
        
        print(f"🔍 Query Classification:")
        print(f"   Type: {classification.query_type}")
        print(f"   Requires Vector Search: {classification.requires_vector_search}")
        print(f"   Reasoning: {classification.reasoning}")
        
        state["requires_vector_search"] = classification.requires_vector_search
        
        if classification.requires_vector_search:
            # Rewrite query for better search
            rewritten = rewrite_query_for_search(query, history)
            state["search_query"] = rewritten
            print(f"📖 Original: {query}")
            print(f"📖 Rewritten: {rewritten}")
        else:
            state["search_query"] = None
    
    return state

def retrieve_from_vector_db(state: GraphState) -> GraphState:
    """Node: Retrieve chunks from vector database"""
    search_query = state.get("search_query")
    
    if search_query:
        chunks, top_score = retrieve_chunks(search_query, k=TOP_K, rerank_k=RERANK_K)
        state["retrieved_chunks"] = chunks
        state["top_score"] = top_score
        
        print(f"✅ Retrieved {len(chunks)} chunks (top score: {top_score:.4f})")
        for i, chunk in enumerate(chunks[:3], 1):  # Show first 3
            preview = chunk.get('text', '')[:200].replace("\n", " ")
            print(f"   Chunk {i}: {preview}...")
    else:
        state["retrieved_chunks"] = []
        state["top_score"] = 0.0
    
    return state

def generate_response(state: GraphState) -> GraphState:
    """Node: Generate final response"""
    messages = state["messages"]
    last_message = messages[-1]
    
    if isinstance(last_message, HumanMessage):
        query = last_message.content
        history = messages[:-1]
        
        if state["requires_vector_search"]:
            chunks = state.get("retrieved_chunks", [])
            top_score = state.get("top_score", 0.0)
            answer = generate_answer_with_context(query, chunks, history, top_score)
        else:
            answer = generate_general_answer(query, history)
        
        # Add assistant response to messages
        state["messages"].append(AIMessage(content=answer))
        print(f"🎯 Response generated ({len(answer)} chars)")
    
    return state

# ---------------- LANGGRAPH WORKFLOW ----------------
def create_legal_assistant_graph():
    """Create the LangGraph workflow"""
    workflow = StateGraph(GraphState)
    
    # Add nodes
    workflow.add_node("classify", should_search_vector_db)
    workflow.add_node("retrieve", retrieve_from_vector_db)
    workflow.add_node("generate", generate_response)
    
    # Define edges
    workflow.set_entry_point("classify")
    
    workflow.add_conditional_edges(
        "classify",
        lambda state: "retrieve" if state.get("requires_vector_search", False) else "generate",
    )
    
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)
    
    return workflow

# ---------------- SESSION MANAGEMENT ----------------
class ChatSession:
    """Manage chat sessions with database persistence"""
    
    def __init__(self, session_id: Optional[str] = None):
        self.session_id = session_id or str(uuid.uuid4())
        self.conn = sqlite3.connect(DB_PATH)
        self._ensure_session_exists()
    
    def _ensure_session_exists(self):
        c = self.conn.cursor()
        c.execute("INSERT OR IGNORE INTO sessions (session_id) VALUES (?)", (self.session_id,))
        c.execute("UPDATE sessions SET last_accessed=CURRENT_TIMESTAMP WHERE session_id=?", (self.session_id,))
        self.conn.commit()
    
    def add_message(self, role: str, content: str, requires_vector_db: bool):
        self.conn.execute(
            "INSERT INTO messages (session_id, role, content, requires_vector_db) VALUES (?,?,?,?)",
            (self.session_id, role, content, requires_vector_db)
        )
        self.conn.commit()
    
    def get_history_messages(self, limit: int = 20) -> List[BaseMessage]:
        """Get conversation history as LangChain messages"""
        rows = self.conn.execute(
            "SELECT role, content FROM messages WHERE session_id=? ORDER BY timestamp ASC LIMIT ?",
            (self.session_id, limit)
        ).fetchall()
        
        messages = []
        for role, content in rows:
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
        
        return messages
    
    def close(self):
        self.conn.close()

# ---------------- MAIN INTERFACE ----------------
def run_query_pipeline(user_query: str, session: ChatSession):
    """Main pipeline for processing queries"""
    print(f"\n{'='*60}")
    print(f"🔎 Query: {user_query}")
    print(f"{'='*60}")
    
    # Get history
    history = session.get_history_messages()
    
    # Create graph state
    initial_state = GraphState(
        messages=history + [HumanMessage(content=user_query)],
        session_id=session.session_id,
        requires_vector_search=False,
        search_query=None,
        retrieved_chunks=[],
        top_score=0.0
    )
    
    # Create and run graph
    workflow = create_legal_assistant_graph()
    
    # Use memory checkpoint for state management
    memory = MemorySaver()
    
    config = {
        "configurable": {
            "thread_id": session.session_id
        }
    }
    
    try:
        # Compile graph with memory
        graph = workflow.compile(checkpointer=memory)
        result = graph.invoke(initial_state, config)
        
        # Get final response
        final_messages = result["messages"]
        assistant_message = final_messages[-1]
        
        if isinstance(assistant_message, AIMessage):
            response_text = assistant_message.content
            
            # Determine if vector search was used
            requires_vec = result.get("requires_vector_search", False)
            
            # Save to database
            session.add_message("user", user_query, requires_vec)
            session.add_message("assistant", response_text, requires_vec)
            
            print(f"\n{'='*60}")
            print(f"🎯 Answer:\n{response_text}")
            print(f"{'='*60}\n")
            
            return response_text
        else:
            return "I couldn't generate a response. Please try again."
    
    except Exception as e:
        print(f"❌ Error in pipeline: {e}")
        import traceback
        traceback.print_exc()
        return f"I encountered an error: {str(e)}"

def interactive_chat():
    """Interactive chat interface"""
    print("\n" + "="*60)
    print("🤖 Supreme Court Legal Assistant (LangChain/LangGraph)")
    print("="*60)
    print("Type 'quit' or 'exit' to end the session.\n")
    
    session = ChatSession()
    
    try:
        while True:
            query = input("You: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Thank you for using the Legal Assistant. Goodbye!")
                break
            
            if not query:
                continue
            
            run_query_pipeline(query, session)
    
    except KeyboardInterrupt:
        print("\n\n👋 Session interrupted. Goodbye!")
    finally:
        session.close()

if __name__ == "__main__":
    interactive_chat()

