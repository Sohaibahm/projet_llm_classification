from pydantic import BaseModel, Field


class PatientData(BaseModel):
    age: int = Field(..., ge=0, le=120)
    sex: int = Field(..., ge=0, le=1, description="0 = femme, 1 = homme")
    chest_pain_type: int = Field(..., ge=0, le=3)
    resting_bp: float = Field(..., ge=60, le=260)
    cholesterol: float = Field(..., ge=80, le=700)
    fasting_blood_sugar: int = Field(..., ge=0, le=1)
    rest_ecg: int = Field(..., ge=0, le=2)
    max_heart_rate: float = Field(..., ge=60, le=230)


class RiskPrediction(BaseModel):
    prediction: str
    probability: float
    model: str


class SymptomRequest(BaseModel):
    symptoms: str = Field(..., min_length=5, max_length=1500)


class DiseasePrediction(BaseModel):
    predicted_disease: str
    confidence: float
    model: str


class AdviceRequest(BaseModel):
    risk_prediction: str
    risk_probability: float = Field(..., ge=0, le=1)
    predicted_disease: str
    symptoms: str = Field(..., min_length=5, max_length=1500)


class AdviceResponse(BaseModel):
    message: str
    provider: str


class CompareRequest(BaseModel):
    patient: PatientData
    symptoms: str = Field(..., min_length=5, max_length=1500)


class CompareResponse(BaseModel):
    risk: RiskPrediction
    disease: DiseasePrediction
    advice: AdviceResponse
