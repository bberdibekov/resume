from ollama import chat
from pydantic import BaseModel, Field
from typing import Dict, List
import requests


class JobDescription(BaseModel):
    core_skills: Dict[str, int] = Field(
        description="Technical & soft skills mapped to importance weight (1-5)"
    )
    key_responsibilities: List[str] = Field(
        description="Typical role functions derived from the text"
    )
    hidden_signals: List[str] = Field(
        description="Industry jargon, methodology hints, culture cues"
    )
    ats_keywords: Dict[str, int] = Field(
        description="ATS-scored terms with priority weight (1-5)"
    )

EXAMPLE = {
  "core_skills": {
    "GMP compliance": 5,
    "sterile manufacturing": 4,
    "validation protocols (IQ/OQ/PQ)": 4,
    "FDA 21 CFR Part 11": 3,
    "risk-based validation": 3,
    "cross-functional collaboration": 3
  },
  "key_responsibilities": [
    "Write and execute validation protocols for sterile filling lines",
    "Perform gap analyses against EU Annex 1 and FDA guidance",
    "Coordinate validation schedules with QA, Manufacturing and Engineering",
    "Review and approve deviation/CAPA records",
    "Support regulatory inspections and authority questions"
  ],
  "hidden_signals": [
    "Emphasis on 'Continued Process Verification' signals move from traditional to life-cycle approach",
    "Frequent mention of 'contamination control strategy' shows new Annex 1 focus",
    "Use of 'Statistics-based validation' implies adoption of ICH Q8-Q12",
    "Small-scale 'pilot batches' preferred before commercial validation lots",
    "Team describes itself as 'quality-first culture' → expect heavy QA oversight"
  ],
  "ats_keywords": {
    "Validation Master Plan": 5,
    "ICH Q8": 4,
    "Media-Fill Simulation": 4,
    "Contamination Control Strategy": 3,
    "Process Performance Qualification": 3,
    "Part 11 compliance": 2
  }
}

r = requests.get("https://api.hh.ru/vacancies/127279920")
job_description = r.json()

prompt = f"""Analyze this job description and extract:
1. Core skills (technical & soft) - weight by frequency/importance
2. Key responsibilities - map to typical role functions
3. Hidden signals - industry jargon, methodology preferences, culture cues
4. ATS keyword priority - which terms are likely scored vs optional

Return as structured JSON with weights 1-5 in original language of the job description.

Job Description: {job_description}
Example output: {EXAMPLE}

"""

response = chat(
    model="gpt-oss:20b",
    messages=[{"role": "user", "content": prompt}],
    format=JobDescription.model_json_schema(),
)

parsed = JobDescription.model_validate_json(response.message.content)
print(parsed.model_dump_json(indent=2))