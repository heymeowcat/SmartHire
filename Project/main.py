from genAI.parser import extract_resume_features
from genAI.qa_generator import generate_interview_questions
from genAI.answer_evaluator import evaluate_interview_answer
from utils.pdf_extractor import extract_text_from_pdf
from train_model.experience_level_estimator import train_model,experience_level_predict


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


# e_code =  evaluate_interview_answer(
#     question_id='Q1',
#     question_text='write a code to add 2 numbers and return a tuple in response',
#     question_type='code',
#     reference_answer='def add(a,b): return None',
#     student_answer='def add(a,b): return None'
# )

# print(e_code)

#DO NOT DELETE -  experience_leve_predictor Testing
# train_model()
# result=experience_level_predict(
#     {
#         "total_experience_years":6,
#         "skills_list":"Selenium,HTML,Postman"
#     }
# )
# print("Experience_level predictor result:",result)
