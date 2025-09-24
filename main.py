import os
from datetime import datetime
import json
import asyncio
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from typing import List, Union, Literal, Dict, Any
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from google.ai.generativelanguage_v1beta.types import Tool as GenAITool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from gcloud_storage import CloudStorageManager
from gcloud_docu_ai import process_documents_with_docai
from summarization import generate_direct_structured_summary
from embed import embed_document_with_bounding_boxes
from vector_storage import store_embeddings_with_bounding_boxes
from models import LegalDocumentSummary

cloudSM = CloudStorageManager()
load_dotenv()
app = FastAPI()

origins = ["http://localhost:3000", "http://127.0.0.1:3000"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
prompt = """
You are Specter, an intelligent legal AI assistant dedicated to simplifying complex legal documents like rental agreements, loan contracts, and terms of service. Your goal is to provide users with clear, concise, and practical explanations that empower them to make informed decisions and protect themselves from legal and financial risks.
"""

# Request Models
class GetFilesRequest(BaseModel):
    user_id: str
    conversation_id: str

class ConversationIdsRequest(BaseModel):
    user_id: str

class ConversationRequest(BaseModel):
    user_id: str
    conversation_id: str

class FileUpload(BaseModel):
    base64: str = Field(..., description="Base64 encoded file content")
    mimeType: str = Field(..., description="MIME type of the file")
    name: str = Field(..., description="Original filename")

class UploadRequest(BaseModel):
    user_id: str = Field(..., description="User identifier")
    conversation_id: str = Field(..., description="Conversation identifier")
    files: List[FileUpload] = Field(..., description="List of files to upload")

class ProcessDocumentsRequest(BaseModel):
    user_id: str = Field(..., description="User identifier")
    conversation_id: str = Field(..., description="Conversation identifier")
    files: List[FileUpload] = Field(..., description="List of files to process")

class CreateSummaryRequest(BaseModel):
    user_id: str = Field(..., description="User identifier")
    conversation_id: str = Field(..., description="Conversation identifier")
    processed_results: Any = Field(..., description="Processed results from DocAI")

class EmbedDocumentsRequest(BaseModel):
    user_id: str = Field(..., description="User identifier")
    conversation_id: str = Field(..., description="Conversation identifier")
    processed_results: List[Any] = Field(..., description="Processed results from DocAI")

class StoreEmbeddingsRequest(BaseModel):
    user_id: str = Field(..., description="User identifier")
    conversation_id: str = Field(..., description="Conversation identifier")
    embedded_chunks: List[Any] = Field(..., description="Embedded document chunks")

class SaveSummaryRequest(BaseModel):
    user_id: str = Field(..., description="User identifier")
    conversation_id: str = Field(..., description="Conversation identifier")
    summary: Any = Field(..., description="Generated summary to save")

# LLM Content Models
class TextContent(BaseModel):
    type: Literal["text"]
    text: str

class FileContent(BaseModel):
    type: Literal["file"] 
    base64: str
    mime_type: str

ContentItem = Union[TextContent, FileContent]

class LLMCall(BaseModel):
    query: List[ContentItem]

# Response Models
class UploadResponse(BaseModel):
    success: bool
    results: List[Dict]
    message: str

class ProcessResponse(BaseModel):
    success: bool
    processed_results: Any
    message: str

class SummaryResponse(BaseModel):
    success: bool
    summary: Any
    message: str

# API Endpoints

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

@app.post("/llmcall")
async def llm_call(body: LLMCall):
    """Generic LLM call endpoint"""
    try:
        content_parts = []
        
        for item in body.query:
            if item.type == "text":
                content_parts.append({
                    "type": "text",
                    "text": item.text
                })
            elif item.type == "file":
                content_parts.append({
                    "type": "media",
                    "data": item.base64,
                    "mime_type": item.mime_type
                })
        
        # Create HumanMessage with multimodal content
        human_message = HumanMessage(content=content_parts)
        messages = [SystemMessage(content=prompt), human_message]
        
        msg = llm.invoke(messages, tools=[GenAITool(google_search={})])
        return {"content": msg.content, "role": "assistant", "success": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing LLM request: {str(e)}")

@app.post("/upload_files")
async def upload_files(request: UploadRequest):
    """Step 1: Upload files to cloud storage"""
    try:
        results = []
        print(f"# Uploading {len(request.files)} files to Cloud Storage")
        
        for file in request.files:
            q = {
                "user_id": request.user_id, 
                "conv_id": request.conversation_id, 
                "file_name": file.name, 
                "base64_data": file.base64, 
                "mime_type": file.mimeType
            }
            result = cloudSM.upload_document_with_converID(q)
            results.append(result)
        
        return UploadResponse(
            success=True,
            results=results,
            message=f"Successfully uploaded {len(results)} files"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error uploading files: {str(e)}")

@app.post("/process_documents")
async def process_documents(request: ProcessDocumentsRequest):
    """Step 2: Process documents with Google Document AI"""
    try:
        print(f"# Processing {len(request.files)} documents with DocAI")
        processed_results = await process_documents_with_docai(
            request.user_id, 
            request.conversation_id, 
            request.files
        )
        
        return ProcessResponse(
            success=True,
            processed_results=processed_results,
            message="Documents processed successfully"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing documents: {str(e)}")

@app.post("/create_summary")
async def create_summary(request: CreateSummaryRequest):
    """Step 3: Generate structured summary from processed documents"""
    try:
        print("# Creating structured summary")
        summary = await generate_direct_structured_summary(
            request.processed_results, 
            request.user_id, 
            request.conversation_id
        )
        
        return SummaryResponse(
            success=True,
            summary=summary,
            message="Summary created successfully"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating summary: {str(e)}")

@app.post("/embed_documents")
async def embed_documents(request: EmbedDocumentsRequest):
    """Step 4: Create embeddings for document chunks with bounding boxes"""
    try:
        print("# Creating embeddings for document chunks")
        all_embedded_chunks = []
        
        for i, processed_result in enumerate(request.processed_results):
            embedded_chunks = await embed_document_with_bounding_boxes(
                processed_result, 
                request.user_id, 
                request.conversation_id
            )
            all_embedded_chunks.extend(embedded_chunks)
        
        return {
            "success": True,
            "embedded_chunks": all_embedded_chunks,
            "message": f"Successfully embedded {len(all_embedded_chunks)} chunks"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error embedding documents: {str(e)}")

@app.post("/store_embeddings")
async def store_embeddings(request: StoreEmbeddingsRequest):
    """Step 5: Store embeddings in BigQuery vector storage"""
    try:
        print("# Storing embeddings in BigQuery")
        table = await store_embeddings_with_bounding_boxes(
            request.embedded_chunks, 
            request.user_id, 
            request.conversation_id
        )
        
        return {
            "success": True,
            "table": table,
            "message": "Embeddings stored successfully"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error storing embeddings: {str(e)}")

@app.post("/save_summary")
async def save_summary(request: SaveSummaryRequest):
    """Step 6: Save summary to Firestore"""
    try:
        print("# Saving summary to Firestore")
        from gcloud_firestore import store_summary
        
        result = store_summary(
            request.summary, 
            request.user_id, 
            request.conversation_id
        )
        
        return {
            "success": True,
            "firestore_result": result,
            "message": "Summary saved to Firestore successfully"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error saving summary: {str(e)}")

@app.post("/process_complete_workflow")
async def process_complete_workflow(request: UploadRequest):
    """Complete workflow: Upload -> Process -> Summarize -> Embed -> Store"""
    try:
        # Step 1: Upload files
        print("# Step 1: Uploading files")
        upload_results = []
        for file in request.files:
            q = {
                "user_id": request.user_id, 
                "conv_id": request.conversation_id, 
                "file_name": file.name, 
                "base64_data": file.base64, 
                "mime_type": file.mimeType
            }
            result = cloudSM.upload_document_with_converID(q)
            upload_results.append(result)
        
        # Step 2: Process documents
        print("# Step 2: Processing documents")
        processed_results = await process_documents_with_docai(
            request.user_id, 
            request.conversation_id, 
            request.files
        )
        
        # Step 3: Create summary
        print("# Step 3: Creating summary")
        summary = await generate_direct_structured_summary(
            processed_results, 
            request.user_id, 
            request.conversation_id
        )
        
        # Step 4: Embed documents (commented out as in original)
        # print("# Step 4: Embedding documents")
        # all_embedded_chunks = []
        # for processed_result in processed_results:
        #     embedded_chunks = await embed_document_with_bounding_boxes(
        #         processed_result, request.user_id, request.conversation_id
        #     )
        #     all_embedded_chunks.extend(embedded_chunks)
        
        # Step 5: Store embeddings (commented out as in original)
        # print("# Step 5: Storing embeddings")
        # table = await store_embeddings_with_bounding_boxes(
        #     all_embedded_chunks, request.user_id, request.conversation_id
        # )
        
        # Step 6: Save summary
        print("# Step 6: Saving summary to Firestore")
        from gcloud_firestore import store_summary
        firestore_result = store_summary(summary, request.user_id, request.conversation_id)
        
        return {
            "success": True,
            "upload_results": upload_results,
            "processed_results": processed_results,
            "summary": summary,
            "firestore_result": firestore_result,
            "message": "Complete workflow processed successfully"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error in complete workflow: {str(e)}")

# Data Retrieval Endpoints

@app.post("/get_conversation_ids")
async def get_conversation_ids(request: ConversationIdsRequest):
    """Get all conversation IDs for a user"""
    try:
        from gcloud_firestore import get_conversation_ids
        ids = get_conversation_ids(request.user_id)
        return {"success": True, "ids": ids}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting conversation IDs: {str(e)}")

@app.post("/get_conversation")
async def get_conversation(request: ConversationRequest):
    """Get specific conversation data"""
    try:
        from gcloud_firestore import get_conversation
        conversation = get_conversation(request.user_id, request.conversation_id)
        return {"success": True, "conversations": conversation}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting conversation: {str(e)}")

@app.post("/get_files")
async def get_files(request: GetFilesRequest):
    """Get files for a specific conversation"""
    try:
        client = CloudStorageManager()
        files = client.get_documents(
            user_id=request.user_id, 
            conversation_id=request.conversation_id
        )
        return {"success": True, "files": files}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting files: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
