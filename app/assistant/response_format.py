from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


class AssistantResponse(BaseModel):
    risk_level: RiskLevel = Field(..., description="Tahmini risk seviyesi.")
    reasons: List[str] = Field(default_factory=list, description="Türkçe gerekçeler.")
    message: str = Field(..., description="Kullanıcıya gösterilecek Türkçe yanıt.")
    handoff_required: bool = Field(default=False, description="Canlı desteğe devir gerekir mi.")
    sources: Optional[List[str]] = Field(default=None, description="Bilgi tabanı kaynakları.")
    