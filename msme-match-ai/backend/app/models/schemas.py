from pydantic import BaseModel
from typing import List

class BorrowerProfile(BaseModel):
    monthly_income: float
    income_stability: str
    seasonality: str
    risk_flags: List[str]

class MatchResult(BaseModel):
    name: str
    interest_rate: str
    rule_score: float
    ml_score: float
    llm_score: float
    match_score: float
    explanation: str

class AnalyzeResponse(BaseModel):
    profile: BorrowerProfile
    matches: List[MatchResult]
