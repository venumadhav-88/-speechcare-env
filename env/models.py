from pydantic import BaseModel, Field
from typing import Literal

class Observation(BaseModel):
    transcript: str
    pitch_mean: float
    pause_duration: float
    speech_rate: float
    articulation_score: float

class Action(BaseModel):
    severity: Literal["normal", "mild", "moderate"]
    confidence: float = Field(ge=0.0, le=1.0)

class Reward(BaseModel):
    value: float = Field(ge=0.0, le=1.0)

class Config:
    schema_extra = {
        "example": {
            "transcript": "I am fine",
            "pitch_mean": 120.0,
            "pause_duration": 0.2,
            "speech_rate": 4.5,
            "articulation_score": 0.9
        }
    }