
# JobMatch AI 🚀

AI-powered job matching and resume optimization platform built using Python, Streamlit, LLM and RAG.

## Features

- Job search using Himalayas public Jobs API
- Semantic job matching using Sentence Transformers
- FAISS-based vector similarity search
- Resume PDF text extraction
- AI-powered job fit analysis using Groq LLM
- RAG-based resume and job description retrieval
- Skill gap analysis
- AI-powered job-specific resume optimization
- Downloadable optimized resume PDF

## Tech Stack

- Python
- Streamlit
- Groq API
- LLM (GPT-OSS 20B)
- RAG
- Sentence Transformers
- FAISS
- Pandas and NumPy
- PyPDF
- ReportLab
- REST API

## How to Run Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/rashilala009-stack/JobMatch-AI.git
   ```

2. Open the project folder:

   ```bash
   cd JobMatch-AI
   ```

3. Create a virtual environment:

   ```bash
   python -m venv venv
   ```

4. Activate it on Windows:

   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

5. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

6. Run the application:

   ```bash
   streamlit run app.py
   ```

7. Enter your Groq API key in the application sidebar.

## Security

Never upload API keys, personal resumes, `.env` files or virtual environments to GitHub.

## Project Status

Developed as a learning project demonstrating semantic search, vector retrieval, LLM integration and RAG-based career assistance.
