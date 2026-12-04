
from src.document_analyzer.analyzer import extract_json

tests = [
    '{"suitability_score": 75, "strengths": [], "skill_gaps": [], "assessment_reasoning": "Good match"}',
    '```json\n{"suitability_score": 80}\n```',
    'Here is the result: {"suitability_score": 90}'
]

for index, response in enumerate(tests, start=1):
    print(f"\nTest {index}:")
    print(extract_json(response))
