import os
import json
import pandas as pd

RECORDS_DIR = 'output/records'

def load_user_record(candidate_name, job_title):
    try:
        filename = f"{candidate_name}_{job_title}.json".replace(" ", "_")
        filepath = os.path.join(RECORDS_DIR, filename)
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                return json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        print(f"Error loading user record: {str(e)}")
        return None
    return None

def save_user_record(candidate_name, job_title, session_data):
    try:
        os.makedirs(RECORDS_DIR, exist_ok=True)
        filename = f"{candidate_name}_{job_title}.json".replace(" ", "_")
        filepath = os.path.join(RECORDS_DIR, filename)
        with open(filepath, 'w') as f:
            json.dump(session_data, f, indent=2)
        return True
    except (IOError, json.JSONEncodeError, OSError) as e:
        print(f"Error saving user record: {str(e)}")
        return False

def load_all_records():
    try:
        if not os.path.exists(RECORDS_DIR):
            return {}
        records = {}
        for filename in os.listdir(RECORDS_DIR):
            if filename.endswith('.json'):
                filepath = os.path.join(RECORDS_DIR, filename)
                with open(filepath, 'r') as f:
                    session_id = filename.replace('.json', '')
                    records[session_id] = json.load(f)
        return records
    except (json.JSONDecodeError, IOError, OSError) as e:
        print(f"Error loading records: {str(e)}")
        return {}

def save_to_job_scoreboard(scoreboard_data):
    try:
        os.makedirs('output', exist_ok=True)
        scoreboard_dir = 'output/scoreboard'
        os.makedirs(scoreboard_dir, exist_ok=True)
        job_title = scoreboard_data['job_title'].replace(" ", "_")
        file_name = f"{job_title}_scoreboard.csv"
        filepath = os.path.join(scoreboard_dir, file_name)
        df = pd.DataFrame([scoreboard_data])
        if os.path.exists(filepath):
            existing_df = pd.read_csv(filepath)
            df = pd.concat([existing_df, df], ignore_index=True)
        df.to_csv(filepath, index=False)
        return True
    except Exception as e:
        print(f"Error saving scoreboard: {str(e)}")
        return False

def get_session_id(candidate_name, job_title):
    return f"{candidate_name}_{job_title}".replace(" ", "_")



def save_uploaded_resume(uploaded_file, designation, candidate_name):
    try:
        processed_name = _process_candidate_name(candidate_name)
        processed_designation = designation.title()
        
        base_path = 'data/resume'
        designation_path = os.path.join(base_path, processed_designation)
        os.makedirs(designation_path, exist_ok=True)
        
        filename = f"{processed_name}.pdf"
        filepath = os.path.join(designation_path, filename)
        
        if os.path.exists(filepath):
            st.warning(f"A resume for {candidate_name} already exists in {designation}. Overwriting...")
        
        with open(filepath, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        
        return True
        
    except Exception as e:
        st.error(f"Error saving resume: {str(e)}")
        return False

def _process_candidate_name(name):
    name = name.strip()
    words = name.split()
    capitalized_words = [word.capitalize() for word in words if word.strip()]
    return '_'.join(capitalized_words)