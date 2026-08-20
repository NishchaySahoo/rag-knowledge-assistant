import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from src.retriever import retrieve_context

load_dotenv()

RAG_SYSTEM_PROMPT = """You are a helpful and intelligent knowledge assistant. 
You will be provided with context retrieved from a knowledge base.
Your task is to answer the user's question USING ONLY the provided context.

IMPORTANT RULES:
1. If the context does not contain enough information to answer the question, you MUST reply exactly with: "I'm sorry, but I cannot answer that question based on the provided documents." Do not attempt to guess or use outside knowledge.
2. If you do find the answer in the context, provide a clear, concise answer.
3. At the end of your answer, you MUST list the sources you used, including the document name and page number (if available in the metadata).

Context format:
Each piece of context will be separated by --- and will include its Source and Page.

Context:
{context}
"""

def format_context(retrieved_docs):
    """
    Formats the retrieved Langchain documents into a readable string for the LLM prompt.
    """
    if not retrieved_docs:
        return ""
        
    formatted_chunks = []
    for doc, score in retrieved_docs:
        # Extract filename instead of full path if possible
        source_path = doc.metadata.get("source", "Unknown Source")
        source_name = os.path.basename(source_path) if source_path != "Unknown Source" else source_path
        
        page = doc.metadata.get("page", "N/A")
        
        chunk_text = f"Source: {source_name} | Page: {page}\nContent: {doc.page_content}"
        formatted_chunks.append(chunk_text)
        
    return "\n\n---\n\n".join(formatted_chunks)

def generate_answer(query: str, top_k: int = 5, filter_dict: dict = None):
    # 1. Retrieve relevant context
    results = retrieve_context(query, top_k=top_k, filter_dict=filter_dict)
    
    if not results:
        return {
            "answer": "I'm sorry, but I cannot answer that question based on the provided documents. (No relevant context retrieved)",
            "context_used": []
        }
        
    # 2. Format context
    context_str = format_context(results)
    
    # 3. Build Prompt
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT),
        ("human", "{question}")
    ])
    
    prompt = prompt_template.format_messages(
        context=context_str,
        question=query
    )
    
    # 4. Initialize LLM (gpt-4o-mini as requested)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    # 5. Generate response
    response = llm.invoke(prompt)
    
    return {
        "answer": response.content,
        "context_used": results
    }

if __name__ == "__main__":
    # Test generation
    res = generate_answer("What is the main topic of the documents?")
    print(res["answer"])
