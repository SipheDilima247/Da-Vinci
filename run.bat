@echo off
call venv\Scripts\activate
streamlit run app.py --server.headless true --server.enableCORS false --server.enableXsrfProtection false --browser.gatherUsageStats false --server.port 8501