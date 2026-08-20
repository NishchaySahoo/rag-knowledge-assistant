import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
from src.ingest import get_collection, INDEX_NAME

load_dotenv()

def get_vector_store():
    collection = get_collection()
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    vector_store = MongoDBAtlasVectorSearch(
        collection=collection,
        embedding=embeddings,
        index_name=INDEX_NAME
    )
    return vector_store

def retrieve_context(query: str, top_k: int = 5, filter_dict: dict = None):
    """
    Retrieves the top_k most similar chunks for a given query.
    Optionally applies a metadata filter (e.g., {"source": "data/doc.pdf"}).
    """
    vector_store = get_vector_store()
    
    # Perform similarity search with score
    # If filter_dict is provided, we use it as a pre_filter for MongoDB
    kwargs = {"k": top_k}
    if filter_dict:
        kwargs["pre_filter"] = filter_dict

    results = vector_store.similarity_search_with_score(
        query=query,
        **kwargs
    )
    
    return results

if __name__ == "__main__":
    # Simple test
    test_query = "Test query"
    print(f"Searching for: {test_query}")
    try:
        results = retrieve_context(test_query)
        for doc, score in results:
            print(f"Score: {score}")
            print(f"Content: {doc.page_content[:100]}...")
            print(f"Metadata: {doc.metadata}")
            print("-" * 50)
    except Exception as e:
        print(f"Error during search (did you ingest data and create the index?): {e}")
