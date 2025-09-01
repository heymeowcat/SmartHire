import streamlit as st
import pandas as pd
import os

def get_resume_files():
    resume_files = []
    try:
        base_path = 'data/resume'
        if not os.path.exists(base_path):
            st.error("Resume directory not found!")
            return resume_files

        for designation in os.listdir(base_path):
            designation_path = os.path.join(base_path, designation)
            if os.path.isdir(designation_path):
                for file in os.listdir(designation_path):
                    if file.endswith('.pdf'):
                        resume_files.append({
                            'designation': designation.replace('_',' ').title(),
                            'filename':file,
                            'display_name': file.replace('.pdf','').replace('_', ' '),
                            'path': os.path.join(designation_path, file)
                        })
    except Exception as e:
        st.error(f"Error loading resume files: {str(e)}")

    return resume_files    

def get_scoreboard_files():
    scoreboard_files = []
    try:
        scoreboard_dir = 'output/scoreboard'
        if not os.path.exists(scoreboard_dir):
            st.warning("Scoreboard directory not found!")
            return scoreboard_files
            
        for filename in os.listdir(scoreboard_dir):
            if filename.endswith('_scoreboard.csv'):
                filepath = os.path.join(scoreboard_dir, filename)
                scoreboard_files.append({
                    'filename': filename,
                    'job_title': filename.replace('_scoreboard.csv', '').replace('_', ' '),
                    'path': filepath
                })
                
    except Exception as e:
        st.error(f"Error loading scoreboard files: {str(e)}")
        
    return scoreboard_files

def load_all_scoreboard_data():
    try:
        scoreboard_files = get_scoreboard_files()
        all_data = []
        
        for file_info in scoreboard_files:
            try:
                df = pd.read_csv(file_info['path'])
                all_data.append(df)
            except Exception as e:
                st.error(f"Error reading {file_info['filename']}: {str(e)}")
        
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            return combined_df
            
        return pd.DataFrame()
        
    except Exception as e:
        st.error(f"Error in load_all_scoreboard_data: {str(e)}")
        return pd.DataFrame()

def load_job_descriptions():
    try:
        df = pd.read_csv('data/job_descriptions.csv')
        return df
    except FileNotFoundError:
        st.warning("Job descriptions File not Found!")
        return pd.DataFrame()

def initialize_data():
    resume_files = get_resume_files()
    job_descriptions = load_job_descriptions()
    return resume_files, job_descriptions