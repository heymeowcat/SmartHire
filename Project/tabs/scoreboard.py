import streamlit as st
from utils.data_loader import load_all_scoreboard_data

def render_scoreboard_tab():
   st.header("Scoreboard Summary")

   scoreboard_df = load_all_scoreboard_data()

   if not scoreboard_df.empty:
       job_titles = list(scoreboard_df['job_title'].unique())
       selected_job_title = st.selectbox("Select a Job Role", job_titles)

       filtered_df = scoreboard_df[scoreboard_df['job_title']== selected_job_title].copy()

       display_df = filtered_df[['candidate_name', 'job_title', 'experience_level', 'resume_score', 'avg_qa_score', 'job_fit_reason']]
       display_df['resume_score'] = display_df['resume_score'].round(2)
       display_df['avg_qa_score'] = display_df['avg_qa_score'].round(2)

       display_df.columns =['Candidate', 'Job Role', 'Experience Level', 'Resume Score', 'Average QA Score', 'Job Fit Reason']

       st.dataframe(display_df)
   else:
       st.info("Please Complete QA Session in the 'Interview QA Session' tab before viewing scoreboard.")
       return
