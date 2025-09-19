from typing import List, Dict, Optional
from langchain_google_genai import ChatGoogleGenerativeAI

from models import LegalDocumentSummary

async def generate_direct_structured_summary(
    document_ai_results: List[dict],  # Results from Document AI
    user_id: str,
    conversation_id: str
) -> LegalDocumentSummary:
    """Generate comprehensive summary using direct analysis with structured output"""
    
    # Prepare comprehensive document context
    document_context = prepare_comprehensive_context(document_ai_results)
    
    # Initialize LLM with structured output
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", 
        temperature=0.8
    )
    
    # Use with_structured_output for guaranteed structure
    structured_llm = llm.with_structured_output(LegalDocumentSummary)
    
    # Comprehensive analysis prompt
    analysis_prompt = f"""
    You are a legal document expert. Analyze these complete legal documents and provide a comprehensive structured summary.

    CRITICAL JSON FORMAT REQUIREMENTS:
    - ALL bounding_box fields must be JSON objects, not strings
    - Correct: "bounding_box": {{"x": 0.2175, "y": 0.5602, "width": 0.6108, "height": 0.0363}}
    - Incorrect: "bounding_box": "x=0.2175, y=0.5602, width=0.6108, height=0.0363"

    Example correct citation format:
    {{
      "source_citation": {{
        "filename": "lease_agreement.pdf",
        "bounding_box": {{"x": 0.2175, "y": 0.5602, "width": 0.6108, "height": 0.0363}},
        "paragraph_text": "Monthly rent is $2,500...",
        "page_number": 1,
        "paragraph_id": "para_1_2"
      }}
    }}

    DOCUMENT CONTEXT WITH BOUNDING BOX MAPPING:
    {document_context}

    ANALYSIS REQUIREMENTS:
    Examine ALL content thoroughly and extract:

    1. **Document Overview**: 
       - Document title and type
       - All parties involved with their roles
       - Effective periods and key dates
       - Total page count

    2. **Financial Terms**: 
       - ALL monetary amounts (rent, fees, deposits, penalties)
       - Payment schedules and due dates
       - Currency and calculation methods
       - Associated risks for each term

    3. **Important Dates**: 
       - Contract start/end dates
       - Notice periods and deadlines
       - Renewal dates
       - Payment due dates
       - Any time-sensitive obligations

    4. **Risk Assessment**: 
       - Analyze ALL clauses for potential risks
       - Identify unusual or concerning terms
       - Assess automatic renewals, penalties, liability exposure
       - Categorize risks by severity (high/medium/low)
       - Provide specific recommendations

    5. **Obligations**: 
       - List ALL responsibilities for each party
       - Include maintenance, payment, notice requirements
       - Specify consequences for non-compliance
       - Categorize by type (financial, legal, access, etc.)

    6. **Summary Highlights**: 
       - Key positive aspects
       - Critical warnings and concerns
       - Notable standard provisions

    CITATION REQUIREMENTS:
    For EVERY piece of information, you MUST provide a source_citation containing:
    - filename: Exact filename from the document context
    - bounding_box: Normalized coordinates {{x, y, width, height}}
    - paragraph_text: The exact text that supports your claim (first 100 characters)
    - page_number: The page where this information appears
    - paragraph_id: The paragraph identifier for frontend highlighting

    CRITICAL INSTRUCTIONS:
    - Only include information that exists in the provided document context
    - Every claim must be traceable to specific document text
    - Use exact paragraph IDs from the bounding box mapping
    - Be comprehensive - don't miss any important information
    - Maintain accuracy - verify all financial amounts and dates

    Analyze the complete documents thoroughly and provide comprehensive coverage.
    """
    
    # Generate structured summary
    summary = await structured_llm.ainvoke(analysis_prompt)
    
    # Validate and enhance citations
    # enhanced_summary = validate_and_enhance_citations(summary, document_ai_results)
    
    return summary

def prepare_comprehensive_context(document_ai_results: List[dict]) -> str:
    """Prepare comprehensive document context with detailed citation mapping"""
    
    context_sections = []
    
    for doc_idx, doc in enumerate(document_ai_results):
        filename = doc['filename']
        full_text = doc['full_text']
        bounding_boxes = doc['bounding_boxes']
        
        # Create detailed document section
        doc_section = f"""
=== DOCUMENT {doc_idx + 1}: {filename} ===

FULL DOCUMENT TEXT:
{full_text}

PARAGRAPH BOUNDING BOX MAPPING:
"""
        
        # Add detailed bounding box information for precise citations
        for box in bounding_boxes:
            box_info = f"""
[PARAGRAPH_ID: {box['id']}]
Filename: {filename}
Page: {box['page_number']}
Coordinates: x={box['coordinates']['x']:.4f}, y={box['coordinates']['y']:.4f}, width={box['coordinates']['width']:.4f}, height={box['coordinates']['height']:.4f}
Text: "{box['text'][:200]}..."
Confidence: {box.get('confidence', 0.0):.2f}
---
"""
            doc_section += box_info
        
        context_sections.append(doc_section)
    
    return "\n\n".join(context_sections)
