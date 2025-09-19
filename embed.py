from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Dict

async def embed_document_with_bounding_boxes(
    document_ai_result: dict,
    user_id: str,
    conversation_id: str
) -> List[dict]:
    """Embed document chunks while preserving bounding box information"""
    
    filename = document_ai_result["filename"]
    full_text = document_ai_result["full_text"]
    bounding_boxes = document_ai_result["bounding_boxes"]
    
    # Initialize embedding model
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"  # Latest Google embedding model
    )
    
    # Smart text splitting - preserving semantic boundaries
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,          # Optimal for legal documents
        chunk_overlap=150,       # Preserve context between chunks
        separators=["\n\n", "\n", ".", "!", "?", ";", ",", " "]
    )
    
    chunks = text_splitter.split_text(full_text)
    
    embedded_chunks = []
    
    for chunk_idx, chunk_text in enumerate(chunks):
        related_boxes = find_related_bounding_boxes(chunk_text, bounding_boxes)
        
        # Generate embedding for chunk text
        embedding_vector = await embeddings.aembed_query(chunk_text)
        
        # Create comprehensive metadata
        chunk_metadata = {
            "user_id": user_id,
            "conversation_id": conversation_id,
            "filename": filename,
            "chunk_id": f"{conversation_id}_{filename}_{chunk_idx}",
            "chunk_index": chunk_idx,
            "text": chunk_text,
            "related_bounding_boxes": related_boxes,
            "page_numbers": list(set([box["page_number"] for box in related_boxes])),
            "total_chunks": len(chunks),
            "chunk_character_count": len(chunk_text)
        }
        
        embedded_chunks.append({
            "chunk_id": chunk_metadata["chunk_id"],
            "embedding": embedding_vector,
            "metadata": chunk_metadata
        })
    
    return embedded_chunks

def find_related_bounding_boxes(chunk_text: str, bounding_boxes: List[dict]) -> List[dict]:
    """Find bounding boxes that contain text overlapping with the chunk"""
    
    chunk_words = set(chunk_text.lower().split())
    related_boxes = []
    
    for box in bounding_boxes:
        box_words = set(box["text"].lower().split())
        
        # Calculate word overlap between chunk and bounding box
        overlap = len(chunk_words.intersection(box_words))
        overlap_ratio = overlap / len(box_words) if box_words else 0
        
        # Include box if significant overlap (threshold: 30% of box words)
        if overlap_ratio >= 0.3 or overlap >= 3:
            related_boxes.append({
                "id": box["id"],
                "text": box["text"],
                "page_number": box["page_number"],
                "coordinates": box["coordinates"],
                "confidence": box.get("confidence", 0.0),
                "overlap_ratio": overlap_ratio
            })
    
    # Sort by overlap ratio (most relevant first)
    related_boxes.sort(key=lambda x: x["overlap_ratio"], reverse=True)
    
    return related_boxes
