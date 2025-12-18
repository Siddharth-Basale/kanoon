# Supreme Court Legal Assistant API

Professional FastAPI application with JWT authentication, validation, and comprehensive legal query processing.

## Features

- ✅ **JWT Authentication** - Secure token-based authentication
- ✅ **Request/Response Validation** - Pydantic models for type safety
- ✅ **Comprehensive Chunk Metadata** - Returns full chunk information in JSON
- ✅ **Session Management** - Conversation history tracking
- ✅ **Error Handling** - Professional error responses
- ✅ **CORS Support** - Cross-origin resource sharing enabled
- ✅ **Auto-generated Docs** - Swagger UI at `/docs`

## Installation

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Set up environment variables:**
Create a `.env` file:
```env
OPENAI_API_KEY=your_openai_api_key
SECRET_KEY=your-secret-key-for-jwt-change-in-production
ADMIN_USERNAME=admin
ADMIN_PASSWORD=your-secure-password
```

3. **Run the API:**
```bash
python main.py
```

Or with uvicorn directly:
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

## API Endpoints

### 1. Authentication

#### Login
```http
POST /api/v1/auth/login
Content-Type: application/json

{
  "username": "admin",
  "password": "admin123"
}
```

**Response:**
```json
{
  "access_token": "eyJ0eXAiOiJKV1QiLCJhbGc...",
  "token_type": "bearer",
  "expires_in": 86400
}
```

### 2. Chat

#### Process Legal Query
```http
POST /api/v1/chat
Authorization: Bearer <token>
Content-Type: application/json

{
  "query": "What is the law on bail?",
  "session_id": "optional-session-id"
}
```

**Response:**
```json
{
  "answer": "Based on the retrieved judgments...",
  "session_id": "uuid-here",
  "requires_vector_search": true,
  "query_classification": {
    "requires_vector_search": true,
    "query_type": "legal_research",
    "reasoning": "Query asks about legal provisions"
  },
  "chunks": [
    {
      "case_number": 1,
      "file": "Case_Name_vs_Other_Party_on_Date.pdf",
      "year": "2020",
      "chunk_index": 5,
      "text": "The relevant legal text...",
      "similarity_score": 0.85,
      "metadata": {}
    }
  ],
  "top_similarity_score": 0.85,
  "processing_time": 2.345
}
```

### 3. Sessions

#### Get Session History
```http
GET /api/v1/sessions/{session_id}/history?limit=20
Authorization: Bearer <token>
```

#### Delete Session
```http
DELETE /api/v1/sessions/{session_id}
Authorization: Bearer <token>
```

### 4. Health Check

#### Health Status
```http
GET /api/v1/health
```

## Authentication

All endpoints except `/api/v1/auth/login` and `/api/v1/health` require authentication.

Include the JWT token in the Authorization header:
```
Authorization: Bearer <your-token>
```

## Response Models

### ChunkMetadata
- `case_number`: Order in retrieval results
- `file`: Source PDF filename
- `year`: Year of judgment
- `chunk_index`: Chunk index within the file
- `text`: Full chunk text content
- `similarity_score`: Relevance score (0-1)
- `metadata`: Additional metadata fields

### ChatResponse
- `answer`: Generated legal answer
- `session_id`: Conversation session ID
- `requires_vector_search`: Whether vector DB was searched
- `query_classification`: Query analysis results
- `chunks`: Array of retrieved chunks with full metadata
- `top_similarity_score`: Best match score
- `processing_time`: Processing duration in seconds

## Error Handling

The API returns structured error responses:

```json
{
  "error": "Error message",
  "detail": "Detailed error information",
  "status_code": 400
}
```

Common status codes:
- `200`: Success
- `400`: Bad Request (validation error)
- `401`: Unauthorized (invalid/missing token)
- `403`: Forbidden (disabled account)
- `500`: Internal Server Error

## API Documentation

Interactive API documentation available at:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Example Usage

### Python
```python
import requests

# Login
response = requests.post("http://localhost:8000/api/v1/auth/login", json={
    "username": "admin",
    "password": "admin123"
})
token = response.json()["access_token"]

# Chat
headers = {"Authorization": f"Bearer {token}"}
response = requests.post(
    "http://localhost:8000/api/v1/chat",
    json={"query": "What is the law on bail?"},
    headers=headers
)
result = response.json()
print(result["answer"])
print(f"Retrieved {len(result['chunks'])} chunks")
```

### cURL
```bash
# Login
TOKEN=$(curl -X POST "http://localhost:8000/api/v1/auth/login" \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"admin123"}' \
  | jq -r '.access_token')

# Chat
curl -X POST "http://localhost:8000/api/v1/chat" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query":"What is the law on bail?"}'
```

## Security Notes

⚠️ **Production Deployment:**
1. Change `SECRET_KEY` to a strong random value
2. Change default admin credentials
3. Use environment variables for all secrets
4. Configure CORS origins appropriately
5. Use HTTPS in production
6. Consider rate limiting
7. Implement proper user management (database)

## Configuration

Key configuration variables in `main.py`:
- `SECRET_KEY`: JWT signing key
- `ALGORITHM`: JWT algorithm (HS256)
- `ACCESS_TOKEN_EXPIRE_MINUTES`: Token expiration (default: 1440 = 24 hours)
- `DEFAULT_ADMIN_USERNAME`: Default admin username
- `DEFAULT_ADMIN_PASSWORD`: Default admin password

## Integration with chatbot_langchain.py

The API seamlessly integrates with the LangChain/LangGraph chatbot:
- Uses the same query classification logic
- Leverages vector search with FAISS
- Maintains session history
- Returns comprehensive chunk metadata

## License

This project is for educational/research purposes.

