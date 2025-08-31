import json

def GET_PROMPT_RESUME_FEATURES(resume_text):    

    resume_features = '''
                {
                                "full_name": str,
                                "email": str,
                                "phone": str,
                                "education": {
                                    "degree": str,
                                    "major": str,
                                    "university": str,
                                    "start_date": str,
                                    "end_date": str,
                                    "grade": str
                                },
                                "total_experience_years": float,
                                "education_level": str,
                                "leadership_experience": int,   // number of leadership roles (0 if none)
                                "has_research_work": int,       // 1 if candidate has research/publications, else 0
                                "skills": [str],
                                "projects": [str],
                                "certifications": [str]
                            }
                '''
    
    resume_json_dump = json.dumps(resume_features, indent=4)

    PROMPT_RESUME_FEATURES = f"""
            You are an AI assistant that extracts structured information from resumes.

            Convert the following resume text into a JSON object with this schema:

            {resume_json_dump}

            Resume Text:
            {resume_text}

            Requirements:
            - Always output valid JSON.
            - If information is missing, use an empty string "" for strings, 0 for integers/floats, and [] for lists.
            - Do not add extra fields outside the schema.
            - Dates should be in "YYYY-MM" format if available, otherwise "".
            """
    return PROMPT_RESUME_FEATURES


def GET_PROMPT_QA(resume_features,job_description,job_fit_reason,experience_level,resume_score,student_name,job_title):
    
    sample_json = '''
                    [ 
                            { 
                            "id": "Q1", 
                            "type": "concept", 
                            "question": "question detail?", 
                            "reference_answer": "correct anwer of question" 
                            },
                            { 
                            "id": "Q2", 
                            "type": "code", 
                            "question": "question detail?", 
                            "reference_answer": "correct anwer of question" 
                            }
                        ] 
                    '''
    
    sample_json_dump = json.dumps(sample_json, indent=4)

    resume_features_dump = json.dumps(resume_features, indent=4)
    
    PROMPT_QA = f'''
        You are an expert technical interviewer. 

        Based on the given candidate information, generate 5 technical interview questions with reference answers.

        Inputs:
        Resume Features: {resume_features_dump}
        Job Description: {job_description}
        Job Fit Reason: {job_fit_reason}
        Experience Level: {experience_level}
        Resume Score: {resume_score}
        Student Name: {student_name}
        Job Title: {job_title}

        Requirements:
        Generate exactly 5 technical questions:
        3 conceptual/theory-based questions
        2 coding/practical questions

        Each question must include a reference answer.

        The difficulty level should align with the candidate’s experience level.
        If the resume score is low or job fit reason indicates gaps, prioritize fundamental concepts.
        The questions should be highly relevant to the job description and candidate’s skills.
        Output the response strictly in JSON array format as shown below:
        {sample_json_dump}

        '''

    return PROMPT_QA

def GET_PROMPT_CODE_EVALUATOR(
        question_text:str,
        reference_answer:str,
        student_answer:str
):

     PROMPT = f'''
            
            You are a programming evaluator. 
            You will compare a student's code with a reference solution and evaluate it.

            Question: {question_text}

            Evaluation Criteria:
            1. Correctness of the solution.
            2. Syntax and logical accuracy.
            3. Completeness of the answer.
            
            Scoring:
            - Provide a score between 0 (poor) to 10 (perfect).
            - The score must be an integer.

            Output Format (strict JSON only, no explanations outside JSON):
            "score": "between 0-10",
            "feedback": "detailed feedback on the student code"
            

            Now evaluate the following:

            Reference Solution:
            {reference_answer}

            Student's Code:
            {student_answer}

     '''

     return PROMPT


def GET_PROMPT_CONCEPTUAL_FEEDBACK(
        question_text:str,
        reference_answer:str,
        student_answer:str
):

     PROMPT = f'''
            
            You are a programming evaluator. 

            You will compare a student's answer by comparing with a reference solution and evaluate it and provide summary as feedback in 100 workds only.

            Question: {question_text}

            Evaluation Criteria:
            1. Conceptually correctness of Student Answer
            2. Summarize quality of students answer
            
            Now evaluate the following student in context of reference answer:

            Reference Answer:
            {reference_answer}

            Student Answer:
            {student_answer}

     '''

     return PROMPT
