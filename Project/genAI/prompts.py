def get_prompt_resume_features(resume_text):    
    PROMPT = f"""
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
        "total_experience_years": "calculate total years of experience as float",
        "education_level": "Bachelor's/Master's/PhD/Diploma/None",
        "Leadership_experience": "count leadership roles as integer",
        "has_research_work": "1 if research mentioned else 0",
        "skills": ["List", "of", "technical", "skills"],
        "projects": ["List", "of", "project", "names"],
        "certifications": ["List", "of", "certifications"]
    }}

    Rules:
    - Return valid JSON only
    - Use "None" for missing values
    - Calculate experience from work history
    - Include only technical skills
    - Count leadership positions as integer
    """
    return PROMPT


def get_prompt_qa(resume_features, job_description, job_fit_reason, experience_level, resume_score, student_name, job_title):
    PROMPT = f"""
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
    return PROMPT


def get_prompt_job_fit(features, job_description, job_title=""):
    PROMPT = f"""
    Job: {job_title}
    Description: {job_description[:500]} 
    Candidate:
    - Skills: {features.get('skills', [])[:10]}
    - Experience: {features.get('total_experience_years', 0)} years
    - Education: {features.get('education_level', 'None')}
    
    Return JSON:
    {{
        "job_fit": "Fit or Not Fit", 
        "reason": "brief reason (50 words max)"
    }}
    """
    return PROMPT


def get_prompt_code_evaluator(question_text: str, reference_answer: str, student_answer: str):
    PROMPT = f"""
    You are an expert in programming code evaluator. 

    ### Task
    Compare **Student Code** with a **Reference Code**. 
    Evaluate correctness, completeness and code quality.

    ### Question: 
    {question_text}
    
    ### Reference Code: 
    {reference_answer}
    
    ### Student Code: 
    {student_answer}

    ### Evaluation Criteria:
    1. Correctness of the solution.
    2. Syntax and logical accuracy.
    3. Completeness of the answer.
    
    ### Scoring:
    - Provide a score between 0 (poor) to 10 (perfect).
    - The score must be an integer.

    Return evaluation as valid JSON in this exact format:
    {{
        "score": "number between 0-10",
        "feedback": "detailed feedback on code quality, correctness, and improvements"
    }}
    """
    return PROMPT


def get_prompt_conceptual_feedback(question_text: str, reference_answer: str, student_answer: str):
    PROMPT = f"""
    You are a programming evaluator. 

    You will compare a student's answer by comparing with a reference solution and evaluate it and provide feedback summary in just 50 words.

    Question: {question_text}

    Evaluation Criteria:
    1. Conceptual Answer
    2. Summarize quality of students answer
    
    Now evaluate the following:

    Reference Solution:
    {reference_answer}

    Student's Code:
    {student_answer}

    Return JSON:
    {{
        "feedback": "quick summary of feedback in just 50 words"
    }}
    """
    return PROMPT