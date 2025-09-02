import google.generativeai as genai
import json
import re
import logging
from typing import Dict, Any, List, Optional

from config import get_gemini_model, GOOGLE_GEMINI_API

genai.configure(api_key=GOOGLE_GEMINI_API)

model = get_gemini_model()

JSON_BLOCK = "```json"
CODE_BLOCK = "```"


logging.basicConfig(level=logging.ERROR)
logger = logging.getLogger(__name__)

def _log_error(function_name: str, error: Exception, prompt_preview: str = None):
    """Log detailed error information"""
    error_msg = f"Error in {function_name}: {type(error).__name__}: {str(error)}"
    if prompt_preview:
        error_msg += f" | Prompt preview: {prompt_preview[:100]}..."
    logger.error(error_msg)

def _clean_json_response(response_text: str) -> str:
    """Clean and extract JSON from response text"""
    json_text = response_text.strip()
    json_text = re.sub(rf'{JSON_BLOCK}\n?', '', json_text)
    json_text = re.sub(rf'{CODE_BLOCK}\n?', '', json_text)
    return json_text

def generate(prompt):
    return model.generate_content(prompt)

def resume_features(prompt: str) -> Dict[str, Any]:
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

    try:
        response = generate(prompt)
        
        if not response or not hasattr(response, 'text'):
            _log_error("resume_features", Exception("Empty or invalid response from Gemini"), prompt[:100])
            return default_result

        json_text = _clean_json_response(response.text)
        result = json.loads(json_text)

        # Merge with default_result
        for key, value in result.items():
            if key in default_result:
                default_result[key] = value

        return default_result

    except json.JSONDecodeError as e:
        _log_error("resume_features", e, prompt[:100])
        return default_result
    except Exception as e:
        error_str = str(e).lower()
        if any(quota_indicator in error_str for quota_indicator in ['quota', 'rate limit', 'exceeded']):
            _log_error("resume_features", Exception(f"Gemini API Quota/Rate limit: {str(e)}"), prompt[:100])
        elif 'permission' in error_str or 'unauthorized' in error_str:
            _log_error("resume_features", Exception(f"Gemini API Permission error: {str(e)}"), prompt[:100])
        else:
            _log_error("resume_features", e, prompt[:100])
        return default_result

def interview_questions(prompt: str) -> Optional[List[Dict[str, Any]]]:
    try:
        response = generate(prompt)
        
        if not response or not hasattr(response, 'text'):
            _log_error("interview_questions", Exception("Empty or invalid response from Gemini"), prompt[:100])
            return None

        json_text = _clean_json_response(response.text)
        questions = json.loads(json_text)

        if len(questions) != 5:
            questions = questions[:5] if len(questions) > 5 else questions

        for i, q in enumerate(questions):
            q['id'] = f"Q{i+1}"
            if q.get('type') not in ['concept', 'code']:
                q['type'] = 'concept' if i < 3 else 'code'

        return questions

    except json.JSONDecodeError as e:
        _log_error("interview_questions", e, prompt[:100])
        return None
    except Exception as e:
        error_str = str(e).lower()
        if any(quota_indicator in error_str for quota_indicator in ['quota', 'rate limit', 'exceeded']):
            _log_error("interview_questions", Exception(f"Gemini API Quota/Rate limit: {str(e)}"), prompt[:100])
        elif 'permission' in error_str or 'unauthorized' in error_str:
            _log_error("interview_questions", Exception(f"Gemini API Permission error: {str(e)}"), prompt[:100])
        else:
            _log_error("interview_questions", e, prompt[:100])
        return None

def job_fit_evaluation(prompt: str) -> Dict[str, str]:
    try:
        response = generate(prompt)
        
        if not response or not hasattr(response, 'text'):
            _log_error("job_fit_evaluation", Exception("Empty or invalid response from Gemini"), prompt[:100])
            return {
                "job_fit": "Error",
                "reason": "Empty response from Gemini API"
            }

        json_text = _clean_json_response(response.text)
        result = json.loads(json_text)

        return {
            "job_fit": result.get("job_fit", "Not Fit"),
            "reason": result.get("reason", "Unable to determine fit")
        }

    except json.JSONDecodeError as e:
        _log_error("job_fit_evaluation", e, prompt[:100])
        return {
            "job_fit": "Error",
            "reason": f"JSON parsing error: Invalid response format from Gemini"
        }
    except Exception as e:
        error_str = str(e).lower()
        if any(quota_indicator in error_str for quota_indicator in ['quota', 'rate limit', 'exceeded']):
            _log_error("job_fit_evaluation", e, prompt[:100])
            return {
                "job_fit": "Error",
                "reason": "Gemini API quota/rate limit exceeded"
            }
        elif 'permission' in error_str or 'unauthorized' in error_str:
            _log_error("job_fit_evaluation", e, prompt[:100])
            return {
                "job_fit": "Error", 
                "reason": "Gemini API authentication/permission error"
            }
        elif 'timeout' in error_str:
            _log_error("job_fit_evaluation", e, prompt[:100])
            return {
                "job_fit": "Error",
                "reason": "Gemini API timeout"
            }
        else:
            _log_error("job_fit_evaluation", e, prompt[:100])
            error_msg = str(e).split(" [",1)[0].strip()
            return {
                "job_fit": "Error",
                "reason": f"Gemini API error: {error_msg}"
            }

def code_evaluation(prompt: str) -> Dict[str, Any]:
    default_data = {'score': 0, 'feedback': ''}
    
    try:
        response = generate(prompt)
        
        if not response or not hasattr(response, 'text'):
            _log_error("code_evaluation", Exception("Empty or invalid response from Gemini"), prompt[:100])
            default_data['feedback'] = 'Error: Empty response from Gemini API'
            return default_data

        response_text = response.text.strip()

        if response_text.startswith(JSON_BLOCK):
            response_text = response_text.replace(JSON_BLOCK, '').replace(CODE_BLOCK, '').strip()
        elif response_text.startswith(CODE_BLOCK):
            response_text = response_text.replace(CODE_BLOCK, '').strip()

        data = json.loads(response_text)
        return data

    except json.JSONDecodeError as e:
        _log_error("code_evaluation", e, prompt[:100])
        default_data['feedback'] = 'Error: Invalid JSON response from Gemini'
        return default_data
    except Exception as e:
        error_str = str(e).lower()
        if any(quota_indicator in error_str for quota_indicator in ['quota', 'rate limit', 'exceeded']):
            _log_error("code_evaluation", e, prompt[:100])
            default_data['feedback'] = 'Error: Gemini API quota/rate limit exceeded'
        elif 'permission' in error_str or 'unauthorized' in error_str:
            _log_error("code_evaluation", e, prompt[:100])
            default_data['feedback'] = 'Error: Gemini API authentication/permission error'
        elif 'timeout' in error_str:
            _log_error("code_evaluation", e, prompt[:100])
            default_data['feedback'] = 'Error: Gemini API timeout'
        else:
            _log_error("code_evaluation", e, prompt[:100])
            default_data['feedback'] = f'Error: Gemini API error ({type(e).__name__})'
        
        return default_data

def concept_evaluation(prompt: str) -> Dict[str, str]:
    try:
        response = generate(prompt)
        
        if not response or not hasattr(response, 'text'):
            _log_error("concept_evaluation", Exception("Empty or invalid response from Gemini"), prompt[:100])
            return {"feedback": "Error: Empty response from Gemini API"}

        response_text = response.text.strip()

        if response_text.startswith(JSON_BLOCK):
            response_text = response_text.replace(JSON_BLOCK, '').replace(CODE_BLOCK, '').strip()
        elif response_text.startswith(CODE_BLOCK):
            response_text = response_text.replace(CODE_BLOCK, '').strip()

        data = json.loads(response_text)
        return data

    except json.JSONDecodeError as e:
        _log_error("concept_evaluation", e, prompt[:100])
        return {"feedback": "Error: Invalid JSON response format from Gemini"}
    except Exception as e:
        error_str = str(e).lower()
        if any(quota_indicator in error_str for quota_indicator in ['quota', 'rate limit', 'exceeded']):
            _log_error("concept_evaluation", e, prompt[:100])
            return {"feedback": "Error: Gemini API quota/rate limit exceeded"}
        elif 'permission' in error_str or 'unauthorized' in error_str:
            _log_error("concept_evaluation", e, prompt[:100])
            return {"feedback": "Error: Gemini API authentication/permission error"}
        elif 'timeout' in error_str:
            _log_error("concept_evaluation", e, prompt[:100])
            return {"feedback": "Error: Gemini API timeout"}
        else:
            _log_error("concept_evaluation", e, prompt[:100])
            return {"feedback": f"Error: Gemini API error ({type(e).__name__})"}