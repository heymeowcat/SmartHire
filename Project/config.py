from dotenv import load_dotenv
import os
load_dotenv()
import google.generativeai as genai

GOOGLE_GEMINI_API = os.getenv('GEMINI_API_KEY')
api_keys = [
    os.getenv('GEMINI_API_KEY_1'),
    os.getenv('GEMINI_API_KEY_2'),
    os.getenv('GEMINI_API_KEY_3'),
    os.getenv('GEMINI_API_KEY_4'),
]

current_key_index = 0

def get_gemini_model():
    global current_key_index
    try:  
        genai.configure(api_key=api_keys[current_key_index])
        current_key_index = (current_key_index+1) % len(api_keys)
        model = genai.GenerativeModel('gemini-1.5-flash')
        print("getting gemini model was Success")
        return model
    except Exception:
        current_key_index = (current_key_index+1) % len(api_keys)
        genai.configure(api_key=api_keys[current_key_index])
        model = genai.GenerativeModel('gemini-1.5-flash')
        print("getting gemini model was Failed")
        return model

GOOGLE_GEMINI_MODEL = 'gemini-2.5-pro'





