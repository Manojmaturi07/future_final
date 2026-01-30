from pydantic import BaseModel, Field
from typing import List

class CareerRoadmap(BaseModel):
    suggested_career: str = Field(description="The professional title of the career path.")
    current_standing: str = Field(description="Analysis of how the user's stream/skills match their goal.")
    missing_skills: List[str] = Field(description="List of specific skills the user needs to learn.")
    milestones: List[str] = Field(description="A 5-step actionable roadmap to achieve the goal.")
    recommended_resources: List[str] = Field(description="Suggested courses, certifications, or books.")