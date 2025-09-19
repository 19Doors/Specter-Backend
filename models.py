from pydantic import BaseModel, Field
from typing import List, Dict, Optional
from enum import Enum
import json

# Enums for categorical fields
class RiskLevel(str, Enum):
    STANDARD = "standard"
    MEDIUM = "medium"
    HIGH = "high"

class Importance(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class HighlightType(str, Enum):
    POSITIVE = "positive"
    WARNING = "warning"
    NEUTRAL = "neutral"

class ObligationCategory(str, Enum):
    FINANCIAL = "financial"
    ACCESS = "access"
    MAINTENANCE = "maintenance"
    LEGAL = "legal"
    OTHER = "other"

# Core citation model with filename, bounding box, and text
class BoundingBox(BaseModel):
    x: float = Field(..., description="Bounding box x coordinate")
    y: float = Field(..., description="Bounding box y coordinate")
    width: float = Field(..., description="Bounding box width")
    height: float = Field(..., description="Bounding box height")

class SourceCitation(BaseModel):
    filename: str = Field(..., description="Name of the source document file")
    bounding_box: BoundingBox = Field(..., description="Bounding box coordinates {x, y, width, height}")
    paragraph_text: str = Field(..., description="Exact text from the source paragraph")
    page_number: int = Field(..., description="Page number in the document")
    paragraph_id: str = Field(..., description="Unique paragraph identifier for frontend highlighting")

class PrimaryParty(BaseModel):
    role: str = Field(..., description="Role of the party (e.g., Tenant, Landlord)")
    name: str = Field(..., description="Name of the party")
    source_citation: SourceCitation

class DocumentOverview(BaseModel):
    title: str = Field(..., description="Brief document title or type")
    primary_parties: List[PrimaryParty] = Field(..., description="All primary parties involved")
    document_type: str = Field(..., description="Type of legal document")
    effective_period: str = Field(..., description="Effective date range")
    total_pages: int = Field(..., description="Total pages across all documents")

class FinancialTerm(BaseModel):
    term: str = Field(..., description="Name of the financial term")
    amount: str = Field(..., description="Amount with currency formatting")
    description: str = Field(..., description="Description and payment terms")
    source_citation: SourceCitation
    risk_level: RiskLevel = Field(..., description="Risk assessment level")

class ImportantDate(BaseModel):
    event: str = Field(..., description="Event name")
    date: str = Field(..., description="Date or date description")
    description: str = Field(..., description="Event description")
    source_citation: SourceCitation
    importance: Importance = Field(..., description="Importance level")

class RiskItem(BaseModel):
    title: str = Field(..., description="Risk title")
    description: str = Field(..., description="Risk description")
    why_risky: str = Field(..., description="Explanation of why this is risky")
    recommendation: str = Field(..., description="Recommended action")
    source_citation: SourceCitation
    severity: Severity = Field(..., description="Severity level")

class RiskAssessment(BaseModel):
    overall_risk_score: int = Field(..., ge=1, le=10, description="Overall risk score 1-10")
    risk_summary: str = Field(..., description="Brief risk summary")
    high_risk_items: List[RiskItem] = Field(default=[], description="High-risk items")
    medium_risk_items: List[RiskItem] = Field(default=[], description="Medium-risk items")
    low_risk_items: Optional[List[RiskItem]] = Field(default=[], description="Low-risk items")

class Obligation(BaseModel):
    party: str = Field(..., description="Responsible party")
    obligation: str = Field(..., description="Obligation description")
    consequence: str = Field(..., description="Consequence of non-compliance")
    source_citation: SourceCitation
    category: ObligationCategory = Field(..., description="Obligation category")

class SummaryHighlight(BaseModel):
    type: HighlightType = Field(..., description="Highlight type")
    text: str = Field(..., description="Highlight text")
    source_citation: SourceCitation

class LegalDocumentSummary(BaseModel):
    document_overview: DocumentOverview
    key_financial_terms: List[FinancialTerm]
    important_dates: List[ImportantDate]
    risk_assessment: RiskAssessment
    key_obligations: List[Obligation]
    summary_highlights: List[SummaryHighlight]
    
    class Config:
        use_enum_values = True
