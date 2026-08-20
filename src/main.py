import argparse
import sys
from src.ingest import process_and_store
from src.generator import generate_answer

def main():
    parser = argparse.ArgumentParser(description="RAG Knowledge Assistant CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents from data/ directory into MongoDB Atlas")
    ingest_parser.add_argument("--data_dir", type=str, default="data", help="Directory containing documents (PDFs/TXTs)")
    
    # Chat command
    chat_parser = subparsers.add_parser("chat", help="Chat with the Knowledge Assistant")
    chat_parser.add_argument("--top_k", type=int, default=5, help="Number of chunks to retrieve")
    chat_parser.add_argument("--source", type=str, default=None, help="Optional metadata filter to limit search to a specific document name (regex match on source path)")
    
    args = parser.parse_args()
    
    if args.command == "ingest":
        print(f"Starting ingestion process from '{args.data_dir}'...")
        process_and_store(args.data_dir)
        
    elif args.command == "chat":
        print("Welcome to the RAG Knowledge Assistant! (Type 'quit' or 'exit' to stop)")
        while True:
            try:
                user_query = input("\nYou: ")
                if user_query.lower() in ['quit', 'exit']:
                    break
                
                if not user_query.strip():
                    continue
                
                filter_dict = None
                if args.source:
                    # In MongoDB Atlas Vector Search, you can filter on metadata
                    # Assuming langchain stores full path in 'source' metadata
                    filter_dict = {"source": {"$regex": args.source}}
                
                print("Thinking...")
                result = generate_answer(user_query, top_k=args.top_k, filter_dict=filter_dict)
                
                print("\nAssistant:")
                print(result["answer"])
                
                print("\n--- Retrieval Info ---")
                for i, (doc, score) in enumerate(result["context_used"], 1):
                    import os
                    source = doc.metadata.get('source', 'Unknown')
                    source_name = os.path.basename(source) if source != 'Unknown' else source
                    page = doc.metadata.get('page', 'N/A')
                    print(f"  [{i}] Source: {source_name}, Page: {page}, Sim. Score: {score:.4f}")
                print("----------------------")
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"An error occurred: {e}")
                
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
