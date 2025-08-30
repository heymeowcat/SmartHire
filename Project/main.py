from genAI.parser import extract_resume_features
from genAI.qa_generator import generate_interview_questions
from utils.pdf_extractor import extract_text_from_pdf



### DO DOT DELETE - THIS IS FOR TESTING 
# resume_text = extract_text_from_pdf('Project/data/resume/Software Developer/Aashik.pdf')

# resume_features =  extract_resume_features(text=resume_text)

# q_a=  generate_interview_questions(
#             resume_features=resume_features,
#             job_description='Python developed skill with AI tools',
#             job_fit_reason='good handson',
#             experience_level='Mid',
#             job_title='Software Developer',
#             resume_score=7.5,
#             student_name='Aashik'
#         )

# print(q_a)
