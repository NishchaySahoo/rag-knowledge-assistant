# RAG Knowledge Assistant

This project implements a Retrieval-Augmented Generation (RAG) Knowledge Assistant using Python, MongoDB Atlas Vector Search, Langchain, and OpenAI models.

## Complete Workflow & Architecture

The architecture consists of two main pipelines: Ingestion and Retrieval-Generation.

### 1. Ingestion Pipeline (`src/ingest.py`)
**Documents → Text Extraction → Chunking → Embedding Model → MongoDB Atlas Vector Database**

- **Upload:** Place your PDF or TXT documents into the `data/` directory.
- **Extraction:** The system loads and extracts text from these documents using Langchain's document loaders.
- **Chunking:** The extracted text is split into smaller, overlapping chunks (using `RecursiveCharacterTextSplitter`) to preserve context and keep within the context window limits of embedding models.
- **Embedding:** Each text chunk is converted into a high-dimensional vector (embedding) using OpenAI's `text-embedding-3-small` model. This vector captures the semantic meaning of the chunk.
- **Storage:** The text chunk, its embedding, and metadata (like source document and page number) are stored in a MongoDB Atlas collection.

### 2. Retrieval & Generation Pipeline (`src/retriever.py` & `src/generator.py`)
**User Query → Query Embedding → MongoDB Vector Search → Top Relevant Chunks → Prompt with Context → LLM → Final Answer**

- **Querying:** When a user asks a question, the question is converted into an embedding using the exact same embedding model.
- **Retrieval:** MongoDB Atlas Vector Search performs an approximate nearest neighbor (ANN) search to find the document chunks whose embeddings are most semantically similar to the user's query embedding.
- **Context Construction:** The top *k* relevant chunks (along with similarity scores and metadata) are retrieved.
- **Generation:** These chunks are formatted and injected into a carefully designed prompt alongside the user's original question.
- **LLM Response:** The Large Language Model (`gpt-4o-mini`) reads the prompt and generates a response. It is strictly instructed to rely *only* on the provided context (to prevent hallucination) and to provide source attribution (document name and page). If the answer isn't in the context, it provides an explicit fallback response.

## Setup Instructions

### 1. Prerequisites
- Python 3.9+
- A [MongoDB Atlas](https://www.mongodb.com/cloud/atlas) account and cluster.
- An [OpenAI API Key](https://platform.openai.com/).

### 2. Installation
1. Navigate to the project directory:
   ```bash
   cd rag_knowledge_assistant
   ```
2. (Optional but recommended) Create a virtual environment:
   ```bash
   python -m venv venv
   # Windows: venv\Scripts\activate
   # Mac/Linux: source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### 3. Environment Variables
Copy `.env.example` to `.env` and fill in your credentials:
```bash
cp .env.example .env
```
Ensure you set:
- `MONGODB_URI`: Your MongoDB connection string.
- `OPENAI_API_KEY`: Your OpenAI API key.

### 4. MongoDB Atlas Vector Search Setup
Before ingesting data, you must create a Vector Search Index in your MongoDB Atlas cluster:
1. Go to your MongoDB Atlas dashboard -> Database -> **Atlas Search**.
2. Click **Create Search Index** -> **JSON Editor**.
3. Select the `rag_db` database and `knowledge_base` collection (these will be created automatically upon first insertion, but you can create them manually to set up the index).
4. Use the following JSON configuration for the index. **Make sure the index name is `vector_index`**:
   ```json
   {
     "fields": [
       {
         "numDimensions": 1536,
         "path": "embedding",
         "similarity": "cosine",
         "type": "vector"
       }
     ]
   }
   ```
5. Wait for the index status to become active.

## Usage

### Ingesting Documents
1. Place some `.pdf` or `.txt` files in the `data/` folder.
2. Run the ingestion command:
   ```bash
   python -m src.main ingest
   ```
This will chunk your documents, generate embeddings, and upload them to MongoDB.

### Chatting with the Assistant
Run the chat interface:
```bash
python -m src.main chat
```
You can now ask questions about the documents. The assistant will retrieve relevant chunks, display similarity scores, and provide answers with source attribution.

**Options:**
- `--top_k 5`: Change the number of chunks retrieved (default is 5).
- `--source mydoc.pdf`: Filter the search to only look at documents containing "mydoc.pdf" in their name.
