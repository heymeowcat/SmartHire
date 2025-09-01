import google.generativeai as genai
import json
import re

from config import get_gemini_model, GOOGLE_GEMINI_API, GOOGLE_GEMINI_MODEL

genai.configure(api_key=GOOGLE_GEMINI_API)

# uncomment if you prefer to use single key
# model = genai.GenerativeModel(GOOGLE_GEMINI_MODEL)
model = get_gemini_model()


def generate(prompt):
    return model.generate_content(prompt)

def resume_features(prompt:str)-> dict:
    try:
        response = generate(prompt)

        json_text = response.text.strip()
        json_text = re.sub(r'```json\n?', '', json_text)
        json_text = re.sub(r'```\n?', '', json_text)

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
    
    except Exception as e:
        print(f"Error in resume parsing {str(e)}")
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
        json_text = re.sub(r'```json\n?', '', json_text)
        json_text = re.sub(r'```\n?', '', json_text)

        json_text = json_text.replace('```json', '').replace('```', '')

        questions = json.loads(json_text)

        if len(questions) != 5:
            questions = questions[:5] if len(questions) > 5 else questions
            
        for i, q in enumerate(questions):
            q['id'] = f"Q{i+1}"
            if q.get('type') not in ['concept', 'code']:
                q['type'] = 'concept' if i < 3 else 'code'
                
        return questions

    except json.JSONDecodeError as e:
        print("Error parsing JSON:", e)
        questions = None
        
    except Exception as e:
        print(f"Error generating questions: {str(e)}")

    return questions

def job_fit_evaluation(prompt):
    try:
        response = generate(prompt)
        
        json_text = response.text.strip().replace('```json', '').replace('```', '')
        result = json.loads(json_text)
        
        return {
            "job_fit": result.get("job_fit", "Not Fit"),
            "reason": result.get("reason", "Unable to determine fit")
        }
        
    except Exception as e:
        return {
            "job_fit": "Error",
            "reason": "Error in evaluation process"
        }

def code_evaluation(prompt):
    data = { 'score': 0, 'feedback': ''}

    try:
        response = generate(prompt)

        response_text = response.text.strip()
        
        if response_text.startswith('```json'):
            response_text = response_text.replace('```json', '').replace('```', '').strip()
        elif response_text.startswith('```'):
            response_text = response_text.replace('```', '').strip()
        
        data = json.loads(response_text)
        
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON response: {str(e)}")
    except Exception as e:
        print(f"Error evaluating coding answer: {str(e)}")

    return data

def concept_evaluation(prompt):
    try:
        response = generate(prompt)

        response_text = response.text.strip()
        
        if response_text.startswith('```json'):
            response_text = response_text.replace('```json', '').replace('```', '').strip()
        elif response_text.startswith('```'):
            response_text = response_text.replace('```', '').strip()
        
        data = json.loads(response_text)
        return data
        
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON response: {str(e)}")
        return {"feedback": "Error parsing feedback"}
    except Exception as e:
        print(f"Error evaluating conceptual answer: {str(e)}")
        return {"feedback": "Error in evaluation process"}