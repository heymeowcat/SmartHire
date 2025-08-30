import google.generativeai as genai
import json

model = genai.GenerativeModel("")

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

    print(response)

    response_text = response.candidates[0].content.parts[0].text

    if response_text.startswith("```json"):
        response_text = response_text.strip("```").replace("json", "", 1).strip()

    try:
        data = json.loads(response_text)
    except json.JSONDecodeError as e:
        print("Error parsing JSON:", e)
        data = None

    return data
    
