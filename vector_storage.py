from langchain_google_community import BigQueryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.schema import Document
from typing import List, Dict
import json

async def store_embeddings_with_bounding_boxes(
    embedded_chunks: List[dict],
    user_id: str,
    conversation_id: str
) -> str:
    """Store embeddings in BigQuery with comprehensive metadata"""
    PROJECT_ID="817780240534"
    
    # Create table name for user/conversation isolation
    table_name = f"user_{user_id}_conv_{conversation_id}"
    
    # Initialize BigQuery Vector Store
    vector_store = BigQueryVectorStore(
        project_id=PROJECT_ID,
        dataset_name="specter_vectors",
        table_name=table_name,
        location="US",
        embedding=GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    )
    
    # Convert to LangChain documents with rich metadata
    documents = []
    for chunk in embedded_chunks:
        doc = Document(
            page_content=chunk["metadata"]["text"],
            metadata={
                "chunk_id": chunk["chunk_id"],
                "user_id": chunk["metadata"]["user_id"],
                "conversation_id": chunk["metadata"]["conversation_id"],
                "filename": chunk["metadata"]["filename"],
                "chunk_index": chunk["metadata"]["chunk_index"],
                "bounding_boxes": json.dumps(chunk["metadata"]["related_bounding_boxes"]),
                "page_numbers": json.dumps(chunk["metadata"]["page_numbers"]),
                "chunk_character_count": chunk["metadata"]["chunk_character_count"]
            }
        )
        documents.append(doc)
    
    # Store in BigQuery
    await vector_store.aadd_documents(documents)
    
    return table_name
