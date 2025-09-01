import os
import json
import pandas as pd

def load_user_record(candidate_name, job_title):
    try:
        record_dir = 'output/records'
        filename = f"{candidate_name}_{job_title}.json".replace(" ","_")
        filepath = os.path.join(record_dir, filename)

        if os.path.exists(filepath):
            with open(filepath,'r') as f:
                return json.load(f)
    except:
        return None    

def save_user_record(candidate_name, job_title, session_data):
    try: 
        record_dir = 'output/records'
        os.makedirs(record_dir, exist_ok=True)

        filename = f"{candidate_name}_{job_title}.json".replace(" ","_")
        filepath = os.path.join(record_dir, filename)

        with open(filepath,'w') as f:
            json.dump(session_data, f, indent=2)

        return True
    except Exception as e:
        print(f"Error saving user record: {str(e)}")
        return False

def load_all_records():
    try:
        record_dir = 'output/records'
        if not os.path.exists(record_dir): 
            return {}
            
        records = {}
        for filename in os.listdir(record_dir):
            if filename.endswith('.json'):
                filepath = os.path.join(record_dir, filename)
                with open(filepath, 'r') as f:
                    session_id = filename.replace('.json','')
                    records[session_id] = json.load(f)
        return records
    except:
        return {}

def save_to_job_scoreboard(scoreboard_data):
    try:
        os.makedirs('output', exist_ok=True)
    
        scoreboard_dir = 'output/scoreboard'
        os.makedirs(scoreboard_dir, exist_ok=True)
        
        job_title = scoreboard_data['job_title'].replace(" ","_")
        file_name = f"{job_title}_scoreboard.csv"
        filepath = os.path.join(scoreboard_dir,file_name)

        df = pd.DataFrame([scoreboard_data])

        if os.path.exists(filepath):
            existing_df = pd.read_csv(filepath)
            df = pd.concat([existing_df, df], ignore_index=True)

        df.to_csv(filepath, index = False)
        return True
    except Exception as e:
        print (f"Error saving scoreboard: {str(e)}")
        return False

def get_session_id(candidate_name, job_title):
    return f"{candidate_name}_{job_title}".replace(" ", "_")