# from genAI.parser import extract_resume_features
# from genAI.qa_generator import generate_interview_questions
# from genAI.answer_evaluator import evaluate_interview_answer
# from utils.pdf_extractor import extract_text_from_pdf
#from genAI.answer_evaluator import similarity_search_score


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

# reference_answer = 'write a code to add 2 numbers and return a tuple in response'
# student_answer= 'provide add 2 numbers and return a tuple in response'
# score=  similarity_search_score(reference_answer=reference_answer, student_answer=student_answer)
# print('score: ', score)


# from sentence_transformers import SentenceTransformer, util

# model = SentenceTransformer('all-MiniLM-L6-V2')

# reference_answer = 'write a code to add 2 numbers and return a tuple in response'
# student_answer= 'provide add 2 numbers and return a tuple in response'

# student_embed = model.encode(student_answer, convert_to_tensor=True)
# reference_embed = model.encode(reference_answer, convert_to_tensor=True)
 
# similarity =  util.cos_sim(student_embed, reference_embed)

# score = ((similarity.item() + 1)/2) * 10

# print(f'similarity: ', round(score,2))


