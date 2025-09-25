from dotenv import load_dotenv
import os
load_dotenv()
import google.generativeai as genai

GOOGLE_GEMINI_API = os.getenv('GEMINI_API_KEY')
GOOGLE_GEMINI_MODEL = 'gemini-1.5-flash'

api_keys = [
    os.getenv('GEMINI_API_KEY_1'),
    os.getenv('GEMINI_API_KEY_2'),
    os.getenv('GEMINI_API_KEY_3'),
    os.getenv('GEMINI_API_KEY_4'),
]

api_keys = [key for key in api_keys if key is not None]

current_key_index = 0

def get_generation_config():
    return genai.GenerationConfig(
        temperature=0.3,
        top_p=0.8,
        top_k=40,
        max_output_tokens=2048,
        candidate_count=1
    )

def get_safety_settings():
    return [
        {
            "category": "HARM_CATEGORY_HARASSMENT",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        },
        {
            "category": "HARM_CATEGORY_HATE_SPEECH",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        },
        {
            "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", 
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        },
        {
            "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        }
    ]

def create_model(api_key):
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(
        GOOGLE_GEMINI_MODEL,
        generation_config=get_generation_config(),
        safety_settings=get_safety_settings()
    )

def get_gemini_model():
    global current_key_index
    
    current_api_key = api_keys[current_key_index]
    current_key_index = (current_key_index + 1) % len(api_keys)

    try:
        return create_model(current_api_key)
    except Exception:
        current_api_key = api_keys[current_key_index]
        current_key_index = (current_key_index + 1) % len(api_keys)
        return create_model(current_api_key)