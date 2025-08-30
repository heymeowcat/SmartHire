import google.generativeai as genai
import json

from config import GOOGLE_GEMINI_API, GOOGLE_GEMINI_MODEL

genai.configure(api_key=GOOGLE_GEMINI_API)

model = genai.GenerativeModel(GOOGLE_GEMINI_MODEL)

def generate(prompt):
    return model.generate_content(prompt)

def resume_features(prompt):

    response = generate(prompt)

    response_text = response.candidates[0].content.parts[0].text

    if response_text.startswith("```json"):
        response_text = response_text.strip("```").replace("json", "", 1).strip()

    try:
        data = json.loads(response_text)
    except json.JSONDecodeError as e:
        print("Error parsing JSON:", e)
        data = None

    return data

def interview_questions(prompt):
    response = generate(prompt)

    response_text = response.candidates[0].content.parts[0].text

    if response_text.startswith("```json"):
        response_text = response_text.strip("```").replace("json", "", 1).strip()

    try:
        data = json.loads(response_text)
    except json.JSONDecodeError as e:
        print("Error parsing JSON:", e)
        data = None

    return data

def code_evaluation(prompt):
    
    response = generate(prompt)

    response_text = response.candidates[0].content.parts[0].text

    if response_text.startswith("```json"):
        response_text = response_text.strip("```").replace("json", "", 1).strip()

    try:
        data = json.loads(response_text)
    except json.JSONDecodeError as e:
        print("Error parsing JSON:", e)
        data = None

    return data

def concept_evaluation(prompt):
    
    response = generate(prompt)

    response_text = response.candidates[0].content.parts[0].text

    if response_text.startswith("```json"):
        response_text = response_text.strip("```").replace("json", "", 1).strip()

    try:
        data = json.loads(response_text)
    except json.JSONDecodeError as e:
        print("Error parsing JSON:", e)
        data = None

    return data
    
