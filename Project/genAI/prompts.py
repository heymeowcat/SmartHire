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
    Extract the following information from this resume text and return as JSON:

    Resume Text:
    {resume_text}

    Extract and return JSON with exact structure:
    {{
        "full_name": "extract full name",
        "email": "extract email",
        "phone": "extract phone number",
        "education": {{
            "degree": "extract degree",
            "major": "extract major/field",
            "university": "extract university name",
            "start_date": "extract start date",
            "end_date": "extract end date",
            "grade": "extract grade/GPA"
        }},
        "total_experience_years": calculate total years of experience as float,
        "education_level": "Bachelor's/Master's/PhD/Diploma/None",
        "Leadership_experience": count leadership roles as integer,
        "has_research_work": 1 if research mentioned else 0,
        "skills": ["List", "of", "technical", "skills"],
        "projects": ["List", "of", "prject", "names"],
        "certifications": ["List", "of", "certifications"]
    }}

    Rules:
    - Return valid JSON only
    - Use "None" for missing values
    - Calculate experience from work history
    - Include only technical skills
    - Count leadership positions as integer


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

        Based on the given candidate information, Generate 5 technical interview questions with reference answers.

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
    

    PROMPT_QA_V2 = f"""
    Generate interview questions for:
    
    Candidate: {student_name}
    Job Title: {job_title}
    Experience Level: {experience_level}
    Resume Score: {resume_score}/10
    Job Fit: {job_fit_reason}
    
    Candidate Details:
    - Skills: {resume_features.get('skills', [])}
    - Experience: {resume_features.get('total_experience_years', 0)} years
    - Projects: {resume_features.get('projects', [])}
    
    Job Description: {job_description}
    
    Generate exactly 5 questions:
    - 3 Conceptual questions (theory, explanations)
    - 2 Coding questions (programming problems)
    
    Adjust difficulty based on experience level and resume score.
    If resume score is low or job fit has gaps, focus on fundamentals.
    
    Return JSON array:
    [
        {{
            "id": "Q1",
            "type": "concept",
            "question": "conceptual question text",
            "reference_answer": "detailed reference answer"
        }},
        {{
            "id": "Q2", 
            "type": "code",
            "question": "coding problem statement",
            "reference_answer": "working code solution with explanation"
        }}
    ]
    
    Ensure questions are relevant to job requirements and candidate's background.
    """

    return PROMPT_QA_V2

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

    PROMPT_V2 = f"""
    Evaluate this coding answer and return your response as valid JSON:

    Question: {question_text}
    Reference Solution: {reference_answer}
    Student Solution: {student_answer}

    Evaluate based on:
    1. Correctness of logic and approach
    2. Code syntax and structure  
    3. Completeness of solution
    4. Efficiency considerations

    Return evaluation as valid JSON in this exact format:
    {{
        "score": <number between 0-10>,
        "feedback": "<detailed feedback on code quality, correctness, and improvements>"
    }}
    """

    return PROMPT_V2


def GET_PROMPT_CONCEPTUAL_FEEDBACK(
        question_text:str,
        reference_answer:str,
        student_answer:str
):

    # change this prompt later
     PROMPT = f'''
            
            You are a programming evaluator. 

            You will compare a student's answer by comparing with a reference solution and evaluate it and provide feedback summary in just 50 words.

            Question: {question_text}

            Evaluation Criteria:
            1. Conceptual Answer
            2. Summarize quality of students answer
            
            "feedback": "quick summary of feedback in just 50 words"
            
            Now evaluate the following:

            Reference Solution:
            {reference_answer}

            Student's Code:
            {student_answer}

     '''

     return PROMPT