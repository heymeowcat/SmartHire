from dotenv import load_dotenv
import os
import requests
import json
import google.generativeai as genai

load_dotenv()

OPENROUTER_API_KEY = os.getenv('OPENROUTER_API_KEY')

GOOGLE_GEMINI_API = os.getenv('GEMINI_API_KEY')
api_keys = [
    os.getenv('GEMINI_API_KEY_1'),
    os.getenv('GEMINI_API_KEY_2'),
    os.getenv('GEMINI_API_KEY_3'),
    os.getenv('GEMINI_API_KEY_4'),
]

current_key_index = 0

class OpenRouterModel:
    def __init__(self, model_name="google/gemini-2.0-flash-exp:free"):
        self.model_name = model_name
        self.api_key = OPENROUTER_API_KEY
        
    def generate_content(self, prompt, **kwargs):
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        if isinstance(prompt, str):
            messages = [{"role": "user", "content": prompt}]
        else:
            messages = [{"role": "user", "content": str(prompt)}]
        
        data = {
            "model": self.model_name,
            "messages": messages,
        }
        
        for key, value in kwargs.items():
            if key in ['temperature', 'max_tokens', 'top_p']:
                data[key] = value
        
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers=headers,
            data=json.dumps(data)
        )
        response.raise_for_status()
        result = response.json()
        
        return OpenRouterResponse(result)

class OpenRouterResponse:
    
    def __init__(self, response_data):
        self.response_data = response_data
        
    @property
    def text(self):
        """Mimic Gemini's response.text property"""
        return self.response_data['choices'][0]['message']['content']

def get_gemini_model():
    
    return OpenRouterModel("google/gemini-2.0-flash-exp:free")

def get_original_gemini_model():
    global current_key_index
    genai.configure(api_key=api_keys[current_key_index])
    model = genai.GenerativeModel('gemini-1.5-flash')
    
    current_key_index = (current_key_index + 1) % len(api_keys)
    return model

GOOGLE_GEMINI_MODEL = 'gemini-2.5-pro'