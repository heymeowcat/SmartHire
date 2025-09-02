import google.generativeai as genai
import json
import re

from config import get_gemini_model, GOOGLE_GEMINI_API, GOOGLE_GEMINI_MODEL

genai.configure(api_key=GOOGLE_GEMINI_API)

model = get_gemini_model()

JSON_BLOCK = "```json"
CODE_BLOCK = "```"


def generate(prompt):
    return model.generate_content(prompt)


def resume_features(prompt: str) -> dict:
    try:
        response = generate(prompt)

        json_text = response.text.strip()
        json_text = re.sub(rf'{JSON_BLOCK}\n?', '', json_text)
        json_text = re.sub(rf'{CODE_BLOCK}\n?', '', json_text)

        result = json.loads(json_text)

        default_result = {
            "full_name": "None",
            "email": "None",
            "phone": "None",
            "education": {
                "degree": "None",
                "major": "None",
                "university": "None",
                "start_date": "None",
                "end_date": "None",
                "grade": "None",
            },
            "total_experience_years": 0.0,
            "education_level": "None",
            "leadership_experience": "None",
            "has_research_work": 0,
            "skills": [],
            "projects": [],
            "certifications": []
        }

        for key, value in result.items():
            if key in default_result:
                default_result[key] = value

        return default_result

    except Exception:
        return {
            "full_name": "None",
            "email": "None",
            "phone": "None",
            "education": {
                "degree": "None",
                "major": "None",
                "university": "None",
                "start_date": "None",
                "end_date": "None",
                "grade": "None",
            },
            "total_experience_years": 0.0,
            "education_level": "None",
            "leadership_experience": "None",
            "has_research_work": 0,
            "skills": [],
            "projects": [],
            "certifications": []
        }

def interview_questions(prompt):
    try:
        response = generate(prompt)

        json_text = response.text.strip()
        json_text = re.sub(rf'{JSON_BLOCK}\n?', '', json_text)
        json_text = re.sub(rf'{CODE_BLOCK}\n?', '', json_text)

        json_text = json_text.replace(JSON_BLOCK, '').replace(CODE_BLOCK, '')

        questions = json.loads(json_text)

        if len(questions) != 5:
            questions = questions[:5] if len(questions) > 5 else questions

        for i, q in enumerate(questions):
            q['id'] = f"Q{i+1}"
            if q.get('type') not in ['concept', 'code']:
                q['type'] = 'concept' if i < 3 else 'code'

        return questions

    except json.JSONDecodeError:
        questions = None

    except Exception:
        questions = None

    return questions

def job_fit_evaluation(prompt):
    try:
        response = generate(prompt)

        json_text = response.text.strip().replace(JSON_BLOCK, '').replace(CODE_BLOCK, '')
        result = json.loads(json_text)

        return {
            "job_fit": result.get("job_fit", "Not Fit"),
            "reason": result.get("reason", "Unable to determine fit")
        }

    except Exception:
        return {
            "job_fit": "Error",
            "reason": "Error in evaluation process"
        }

def code_evaluation(prompt):
    data = {'score': 0, 'feedback': ''}

    try:
        response = generate(prompt)

        response_text = response.text.strip()

        if response_text.startswith(JSON_BLOCK):
            response_text = response_text.replace(JSON_BLOCK, '').replace(CODE_BLOCK, '').strip()
        elif response_text.startswith(CODE_BLOCK):
            response_text = response_text.replace(CODE_BLOCK, '').strip()

        data = json.loads(response_text)

    except json.JSONDecodeError:
        pass
    except Exception:
        pass

    return data

def concept_evaluation(prompt):
    try:
        response = generate(prompt)

        response_text = response.text.strip()

        if response_text.startswith(JSON_BLOCK):
            response_text = response_text.replace(JSON_BLOCK, '').replace(CODE_BLOCK, '').strip()
        elif response_text.startswith(CODE_BLOCK):
            response_text = response_text.replace(CODE_BLOCK, '').strip()

        data = json.loads(response_text)
        return data

    except json.JSONDecodeError:
        return {"feedback": "Error parsing feedback"}
    except Exception:
        return {"feedback": "Error in evaluation process"}