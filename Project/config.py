from dotenv import load_dotenv
import os
load_dotenv()

GOOGLE_GEMINI_API = os.getenv('GEMINI_API_KEY')
GOOGLE_GEMINI_MODEL = 'gemini-2.5-pro'


