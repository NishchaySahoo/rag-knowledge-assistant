import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader, TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
from pymongo import MongoClient

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")
DB_NAME = "rag_db"
COLLECTION_NAME = "knowledge_base"
INDEX_NAME = "vector_index"

def get_collection():
    if not MONGODB_URI:
        raise ValueError("MONGODB_URI environment variable is not set.")
    client = MongoClient(MONGODB_URI)
    db = client[DB_NAME]
    return db[COLLECTION_NAME]

def load_documents(data_dir: str):
    print(f"Loading documents from {data_dir}...")
    # Load PDFs
    pdf_loader = PyPDFDirectoryLoader(data_dir)
    pdf_docs = pdf_loader.load()
    
    # Load Text files
    txt_loader = DirectoryLoader(data_dir, glob="**/*.txt", loader_cls=TextLoader)
    txt_docs = txt_loader.load()
    
    docs = pdf_docs + txt_docs
    print(f"Loaded {len(docs)} documents.")
    return docs

def process_and_store(data_dir="data"):
    docs = load_documents(data_dir)
    if not docs:
        print("No documents found. Please add PDFs or TXT files to the data/ directory.")
        return

    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True # Helps keep track of original position for metadata
    )
    chunks = text_splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks.")

    print("Generating embeddings and storing in MongoDB...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    collection = get_collection()
    
    # Clear existing data for a fresh start (optional, but good for testing)
    collection.delete_many({})
    print("Cleared existing documents in the collection.")

    # Insert into MongoDB
    MongoDBAtlasVectorSearch.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection=collection,
        index_name=INDEX_NAME
    )
    
    print("Ingestion complete! Data stored in MongoDB Atlas.")

if __name__ == "__main__":
    process_and_store()
