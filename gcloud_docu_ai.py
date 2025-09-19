from pydantic import BaseModel, Field
from typing import List, Union, Literal, Dict
from google.cloud import documentai_v1
from google.api_core.client_options import ClientOptions
import base64

class FileUpload(BaseModel):
    base64: str = Field(..., description="Base64 encoded file content")
    mimeType: str = Field(..., description="MIME type of the file")
    name: str = Field(..., description="Original filename")

async def process_documents_with_docai(user_id: str, conversation_id: str, uploaded_files: List[FileUpload]):
    """Process uploaded documents with Document AI"""
    
    from google.cloud import documentai

    # TODO(developer): Update and uncomment these variables before running the sample.
    project_id = "817780240534"

    # Processor ID as hexadecimal characters.
    # Not to be confused with the Processor Display Name.
    processor_id = "9fb3e62412036bc3"

    # Processor location. For example: "us" or "eu".
    # location = "us"
    
    # Initialize Document AI client

    client = documentai.DocumentProcessorServiceClient()
    processor_name = f"projects/{project_id}/locations/us/processors/{processor_id}"
    
    processed_results = []
    
    for file_info in uploaded_files:
        # Get file from Cloud Storage
        # storage_path = f"users/{user_id}/{conversation_id}/{file_info['filename']}"
        
        # Create Document AI request
        file_bytes = base64.b64decode(file_info.base64)
        raw_document = documentai.RawDocument(
            content=file_bytes,
            mime_type=file_info.mimeType
        )
        
        request = documentai.ProcessRequest(
            name=processor_name,
            raw_document=raw_document,
            imageless_mode=True
        )
        
        # Process document
        result = client.process_document(request=request)
        document = result.document
        
        # Extract key data
        extracted_data = {
            # "file_id": file_info['id'],
            "filename": file_info.name,
            "full_text": document.text,
            "page_count": len(document.pages),
            "bounding_boxes": extract_bounding_boxes(document),
        }
        
        processed_results.append(extracted_data)
    
    return processed_results

def extract_bounding_boxes(document):
    """Extract interactive bounding boxes for frontend highlighting"""
    coordinates = []
    
    for page_num, page in enumerate(document.pages):
        for para_idx, paragraph in enumerate(page.paragraphs):
            # Get text content
            text_anchor = paragraph.layout.text_anchor
            if text_anchor.text_segments:
                start_idx = text_anchor.text_segments[0].start_index
                end_idx = text_anchor.text_segments[0].end_index
                paragraph_text = document.text[start_idx:end_idx]
                
                # Get normalized coordinates
                vertices = paragraph.layout.bounding_poly.normalized_vertices
                
                if vertices and len(vertices) >= 4:
                    coordinates.append({
                        "id": f"para_{page_num}_{para_idx}",
                        "text": paragraph_text,
                        "page_number": page_num + 1,
                        "coordinates": {
                            "x": vertices[0].x,
                            "y": vertices[0].y,
                            "width": vertices[2].x - vertices[0].x,
                            "height": vertices[2].y - vertices[0].y,
                        },
                        "confidence": getattr(paragraph.layout, 'confidence', 0.0)
                    })
    
    return coordinates
