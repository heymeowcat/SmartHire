import plotly.graph_objects as go

def create_radar_chart(resume_features):
    skills_score = min(10, len(resume_features.get('skills', [])))
    cert_score = min(10, len(resume_features.get('certifications', [])) * 2)
    research_score = resume_features.get('has_research_work', 0) * 10
    project_score = min(10, len(resume_features.get('projects', [])) * 2)
    experience_score = min(10, resume_features.get('total_experience_years', 0))
    
    categories = ['Skills', 'Certifications', 'Research Work', 'Project Experience', 'Total Experience']
    values = [skills_score, cert_score, research_score, project_score, experience_score]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        name='Interview Readiness',
        line_color='rgb(1,90,154)'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 10]
            )),
    )
    
    return fig