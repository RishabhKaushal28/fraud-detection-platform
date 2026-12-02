"""
Pydantic Schemas for FastAPI Fraud Detection Backend (Module 6).
"""

from typing import Any, Dict, List, Optional
import math
from pydantic import BaseModel, Field, field_validator


class TransactionInput(BaseModel):
    Time: float = Field(..., description="Seconds elapsed since dataset reference epoch")
    Amount: float = Field(..., ge=0.0, description="Transaction amount in currency units (must be >= 0)")
    V1: float = Field(..., description="PCA latent feature 1")
    V2: float = Field(..., description="PCA latent feature 2")
    V3: float = Field(..., description="PCA latent feature 3")
    V4: float = Field(..., description="PCA latent feature 4")
    V5: float = Field(..., description="PCA latent feature 5")
    V6: float = Field(..., description="PCA latent feature 6")
    V7: float = Field(..., description="PCA latent feature 7")
    V8: float = Field(..., description="PCA latent feature 8")
    V9: float = Field(..., description="PCA latent feature 9")
    V10: float = Field(..., description="PCA latent feature 10")
    V11: float = Field(..., description="PCA latent feature 11")
    V12: float = Field(..., description="PCA latent feature 12")
    V13: float = Field(..., description="PCA latent feature 13")
    V14: float = Field(..., description="PCA latent feature 14")
    V15: float = Field(..., description="PCA latent feature 15")
    V16: float = Field(..., description="PCA latent feature 16")
    V17: float = Field(..., description="PCA latent feature 17")
    V18: float = Field(..., description="PCA latent feature 18")
    V19: float = Field(..., description="PCA latent feature 19")
    V20: float = Field(..., description="PCA latent feature 20")
    V21: float = Field(..., description="PCA latent feature 21")
    V22: float = Field(..., description="PCA latent feature 22")
    V23: float = Field(..., description="PCA latent feature 23")
    V24: float = Field(..., description="PCA latent feature 24")
    V25: float = Field(..., description="PCA latent feature 25")
    V26: float = Field(..., description="PCA latent feature 26")
    V27: float = Field(..., description="PCA latent feature 27")
    V28: float = Field(..., description="PCA latent feature 28")

    @field_validator("*", mode="before")
    @classmethod
    def validate_finite(cls, v):
        if isinstance(v, (int, float)):
            if math.isnan(v) or math.isinf(v):
                raise ValueError("Values must be finite numeric values (NaN and Inf are not permitted).")
        return v


class BatchTransactionInput(BaseModel):
    transactions: List[TransactionInput] = Field(..., max_length=15000, description="List of transactions up to 15,000")


class ConformalConfidence(BaseModel):
    status: str
    prediction_set: List[str]
    coverage_guarantee_legit: float
    coverage_guarantee_fraud: float


class ShapFeatureContribution(BaseModel):
    feature: str
    value: float
    shap_value: float
    contribution: str
    impact: str


class ShapExplanation(BaseModel):
    base_value: float
    top_features: List[ShapFeatureContribution]


class PredictResponse(BaseModel):
    raw_score: float
    fraud_probability: float
    cost_decision: bool
    expected_loss: float
    review_cost: float
    confidence: ConformalConfidence
    action: str
    shap_explanation: Optional[ShapExplanation] = None


class BatchPredictResponse(BaseModel):
    total: int
    flagged_count: int
    review_count: int
    pass_count: int
    total_amount: float
    expected_loss_total: float
    results: List[PredictResponse]
