
import json
import time
import os

from Project.config import get_gemini_model

model = get_gemini_model()

def job_fit_genai_predict(features, job_description, job_title=""):

    prompt = f"""
    Job: {job_title}
    Description: {job_description[:500]}  # Limit to save tokens
    
    Candidate:
    - Skills: {features.get('skills', [])[:10]}  # First 10 skills only
    - Experience: {features.get('total_experience_years', 0)} years
    - Education: {features.get('education_level', 'None')}
    
    Return JSON:
    {{
        "job_fit": "Fit" or "Not Fit", 
        "reason": "brief reason (50 words max)"
    }}
    """
    
    try:
        
        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.1,
                "max_output_tokens": 200, 
            }
        )
        
        json_text = response.text.strip().replace('```json', '').replace('```', '')
        result = json.loads(json_text)
        
        return {
            "job_fit": result.get("job_fit", "Not Fit"),
            "reason": result.get("reason", "Unable to determine fit")
        }
        
    except Exception as e:
        print(f"FREE Gemini error: {str(e)}")
        return {
            "job_fit": "Not Fit",
            "reason": "Error in evaluation process"
        }