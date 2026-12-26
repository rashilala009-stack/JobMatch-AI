import os
import re
import html
import io
from datetime import datetime, timezone

import streamlit as st
import pandas as pd
import numpy as np
import faiss
import requests

from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable, KeepTogether


# ==========================================
# APP CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="JobMatch AI",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 JobMatch AI")
st.caption(
    "AI-powered job matching using semantic search, FAISS, LLM and RAG."
)

st.info(
    "Find relevant jobs, understand skill gaps and get AI-powered "
    "career guidance based on your resume and job descriptions."
)

# Keep results between Streamlit reruns.
if "matching_results" not in st.session_state:
    st.session_state.matching_results = []

if "candidate_profile" not in st.session_state:
    st.session_state.candidate_profile = ""

if "candidate_skills" not in st.session_state:
    st.session_state.candidate_skills = []

if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""

if "total_count" not in st.session_state:
    st.session_state.total_count = 0

if "search_keyword" not in st.session_state:
    st.session_state.search_keyword = ""


# ==========================================
# EMBEDDING MODEL
# ==========================================

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


with st.spinner("Loading semantic search model..."):
    model = load_embedding_model()


# ==========================================
# GROQ API CONFIGURATION
# ==========================================

st.sidebar.header("🤖 AI Configuration")

api_key_input = st.sidebar.text_input(
    "Groq API Key",
    type="password",
    help="Paste your private Groq API key here. Never share it publicly."
)

groq_api_key = api_key_input.strip() or os.getenv("GROQ_API_KEY")
GROQ_MODEL = "openai/gpt-oss-20b"


def get_groq_client():
    if not groq_api_key:
        return None
    return Groq(api_key=groq_api_key)


st.sidebar.caption(f"Model: {GROQ_MODEL}")
st.sidebar.caption("Provider: Groq")
st.sidebar.caption("Your API key is used only for this app session.")


# ==========================================
# JOB API
# ==========================================

@st.cache_data(ttl=1800)
def fetch_jobs(keyword):
    url = "https://himalayas.app/jobs/api/search"

    params = {
        "q": keyword,
        "country": "IN",
        "seniority": "Entry-level",
        "sort": "recent",
        "page": 1
    }

    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        return data.get("jobs", []), data.get("totalCount", 0)

    except requests.RequestException as error:
        st.error(f"Job API error: {error}")
        return [], 0

    except ValueError:
        st.error("Could not read the job API response.")
        return [], 0


# ==========================================
# TEXT CLEANING AND RESUME EXTRACTION
# ==========================================

def clean_html(text):
    if not isinstance(text, str):
        return ""

    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_resume_text(uploaded_file):
    if uploaded_file is None:
        return ""

    try:
        reader = PdfReader(uploaded_file)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()

    except Exception as error:
        st.error(f"Could not read the PDF: {error}")
        return ""


# ==========================================
# SKILL DETECTION
# ==========================================

SKILL_LIST = [
    "Python", "C++", "Java", "JavaScript",
    "HTML", "CSS", "PHP", "React", "Node.js",
    "FastAPI", "Flask", "Django", "REST API",
    "SQL", "MySQL", "PostgreSQL", "MongoDB",
    "Pandas", "NumPy", "Excel", "Power BI",
    "Tableau", "Machine Learning", "Deep Learning",
    "NLP", "LLM", "Generative AI", "RAG",
    "FAISS", "Docker", "AWS", "Azure",
    "Git", "GitHub", "Selenium", "Playwright", "pytest"
]


def detect_skills(text):
    text = str(text).lower()
    detected = []

    for skill in SKILL_LIST:
        pattern = r"(?<!\w)" + re.escape(skill.lower()) + r"(?!\w)"
        if re.search(pattern, text):
            detected.append(skill)

    return detected


def normalize_skills(skills):
    cleaned = []

    for skill in skills:
        skill = str(skill).strip()
        if not skill:
            continue

        matched_known_skill = False
        for known_skill in SKILL_LIST:
            if skill.lower() == known_skill.lower():
                cleaned.append(known_skill)
                matched_known_skill = True
                break

        if not matched_known_skill:
            cleaned.append(skill)

    return list(dict.fromkeys(cleaned))


def calculate_skill_match(candidate_skills, job_text):
    job_skills = detect_skills(job_text)
    candidate_skills = normalize_skills(candidate_skills)

    candidate_lower = {skill.lower() for skill in candidate_skills}
    job_lower = {skill.lower() for skill in job_skills}

    matched = [skill for skill in candidate_skills if skill.lower() in job_lower]
    missing = [skill for skill in job_skills if skill.lower() not in candidate_lower]

    coverage = (
        (len(matched) / len(job_skills)) * 100
        if job_skills else None
    )

    return matched, missing, coverage, job_skills


# ==========================================
# JOB INFORMATION HELPERS
# ==========================================

def format_salary(job):
    minimum = job.get("minSalary")
    maximum = job.get("maxSalary")
    currency = job.get("currency") or ""

    if minimum is not None and pd.isna(minimum):
        minimum = None
    if maximum is not None and pd.isna(maximum):
        maximum = None

    if minimum is None and maximum is None:
        return "Not disclosed"
    if minimum is not None and maximum is not None:
        return f"{currency} {minimum} - {maximum} (annual)"
    if minimum is not None:
        return f"From {currency} {minimum}"
    return f"Up to {currency} {maximum}"


def check_expiry(expiry):
    if not expiry:
        return "Expiry date not specified"

    expiry_date = pd.to_datetime(expiry, utc=True, errors="coerce")

    if pd.isna(expiry_date):
        return "Expiry date could not be verified"
    if expiry_date < datetime.now(timezone.utc):
        return "Expiry date has passed - verify listing"

    return "Expiry date is in the future"


def check_location(restrictions):
    if not restrictions:
        return "Location restrictions not specified"

    if isinstance(restrictions, str):
        restrictions = [restrictions]

    locations = " ".join(str(item) for item in restrictions).lower()

    if "india" in locations:
        return "India explicitly listed"

    return "India not explicitly listed - verify"


def check_experience(description):
    text = str(description).lower()

    fresher_terms = [
        "fresher", "freshers", "no experience",
        "entry level", "entry-level",
        "graduates welcome", "recent graduates"
    ]

    if any(term in text for term in fresher_terms):
        return "Fresher-friendly wording found", "Potentially suitable"

    year_patterns = re.findall(
        r"(\d+)\+?\s*years?\s+(?:of\s+)?experience",
        text
    )

    if year_patterns:
        required_years = max(int(year) for year in year_patterns)
        if required_years == 0:
            return "No experience required", "Potentially suitable"

        return (
            f"Experience requirement mentions {required_years}+ years",
            "Check the full job description"
        )

    return "Experience requirement unclear", "Needs manual review"


# ==========================================
# RAG: CHUNKING AND FAISS RETRIEVAL
# ==========================================

def create_chunks(text, source, chunk_size=700, overlap=100):
    text = str(text).strip()
    if not text:
        return []

    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)

    while start < len(text):
        chunk = text[start:start + chunk_size].strip()
        if chunk:
            chunks.append({"source": source, "text": chunk})
        start += step

    return chunks


def retrieve_relevant_context(
    resume_text,
    job_text,
    candidate_profile,
    top_k=5
):
    documents = []
    documents.extend(create_chunks(resume_text, "Candidate Resume"))
    documents.extend(create_chunks(job_text, "Job Description"))
    documents.extend(create_chunks(candidate_profile, "Candidate Profile"))

    if not documents:
        return []

    document_texts = [item["text"] for item in documents]

    document_embeddings = model.encode(
        document_texts,
        normalize_embeddings=True
    )

    query = (
        candidate_profile
        + " Required job skills, qualifications, responsibilities "
        + "and candidate experience."
    )

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    dimension = document_embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(np.asarray(document_embeddings, dtype="float32"))

    scores, indices = index.search(
        np.asarray(query_embedding, dtype="float32"),
        min(top_k, len(documents))
    )

    retrieved = []
    for idx in indices[0]:
        if idx >= 0:
            retrieved.append(documents[int(idx)])

    return retrieved


# ==========================================
# LLM + RAG ANALYSIS
# ==========================================

def generate_ai_analysis(resume_text, job_text, candidate_profile):
    client = get_groq_client()

    if client is None:
        return (
            "### Groq API key missing\n\n"
            "Paste your Groq API key in the sidebar, then click "
            "**Generate AI Analysis** again."
        )

    try:
        retrieved_context = retrieve_relevant_context(
            resume_text,
            job_text,
            candidate_profile,
            top_k=5
        )

        if not retrieved_context:
            return "Not enough resume, profile or job information to analyse."

        context_text = "\n\n".join(
            f"Source {number}: {item['source']}\n{item['text']}"
            for number, item in enumerate(retrieved_context, start=1)
        )

        system_prompt = """
You are JobMatch AI, a careful career guidance assistant.

Compare the candidate profile with the job description.

Rules:
1. Use only the supplied candidate profile and retrieved context.
2. Do not invent skills, qualifications or experience.
3. Separate facts from suggestions.
4. Never guarantee job selection.
5. If information is missing, say so.
6. Use simple, beginner-friendly English.
7. Give practical suggestions suitable for a fresher.

Return your response using these headings:
1. Overall Job Fit
2. Candidate Strengths
3. Missing or Unverified Skills
4. Experience and Eligibility Observations
5. Recommended Learning Roadmap
6. Suggested Next Steps
"""

        user_prompt = f"""
CANDIDATE PROFILE:
{candidate_profile}

RETRIEVED RESUME AND JOB INFORMATION:
{context_text}

Analyse the candidate's suitability for this job.

Remember:
- Semantic similarity is not selection probability.
- Do not assume a missing skill is definitely absent.
- Clearly mention unverified requirements.
"""

        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,
            max_completion_tokens=1200
        )

        answer = response.choices[0].message.content
        return answer or "The AI returned an empty response. Please try again."

    except Exception as error:
        return (
            "### AI generation failed\n\n"
            "Please check your Groq API key, model access, internet connection "
            "or account rate limit.\n\n"
            f"**Technical details:** `{error}`"
        )



# ==========================================
# AI RESUME OPTIMIZER + PDF EXPORT
# ==========================================

def generate_job_specific_resume(resume_text, job_text, candidate_profile):
    """Create a truthful, job-specific resume draft using the existing resume."""
    client = get_groq_client()

    if client is None:
        return None, "Groq API key missing. Paste your key in the sidebar."

    if not resume_text.strip():
        return None, (
            "Resume text is empty. Upload a text-based PDF resume first. "
            "Scanned/image-only PDFs may need OCR or a text-based copy."
        )

    system_prompt = """
You are JobMatch AI, a careful resume editor.
Rewrite the candidate's supplied resume for the supplied job description.
STRICT FACTUAL RULES:
- Use ONLY facts, dates, contact details, education, skills, projects and experience present in the source resume or candidate profile.
- Never invent employers, job titles, internships, dates, metrics, certifications, achievements, responsibilities or technologies.
- Do not convert a learning suggestion or job requirement into a claimed candidate skill.
- Do not add a skill unless it is explicitly present in the resume/profile.
- Keep the candidate's real project names and actual scope. Improve wording only.
- If a detail is unclear, omit it rather than guessing.
- Do not add placeholders for missing personal information.
- Preserve factual meaning; do not claim professional experience for a fresher.
- Use ATS-friendly plain text, clear section headings and concise bullet points.
- Prioritize relevant existing information without deleting important factual details.
- Return ONLY the finished resume text, no explanation or markdown code fences.
"""

    user_prompt = f"""
CANDIDATE PROFILE:
{candidate_profile}

SOURCE RESUME (the only source of resume facts):
{resume_text[:14000]}

TARGET JOB DESCRIPTION:
{job_text[:9000]}

Create a tailored, ATS-friendly resume for this exact job.
At the end, add a section titled "REVIEW NOTES" listing any job keywords that are not verified in the candidate's source resume. Do NOT add those unverified keywords to the candidate's Skills section.
"""

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2,
            max_completion_tokens=2200
        )
        answer = response.choices[0].message.content
        if not answer or not answer.strip():
            return None, "The AI returned an empty resume. Please try again."
        return answer.strip(), None
    except Exception as error:
        return None, (
            "Resume generation failed. Check your Groq API key, model access, "
            f"internet connection or account rate limit. Technical details: {error}"
        )


def create_resume_pdf(resume_text):
    """Build a downloadable PDF from the user-reviewed resume text."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=42,
        leftMargin=42,
        topMargin=38,
        bottomMargin=38,
        title="JobMatch AI - Optimized Resume"
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ResumeTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=17, leading=21, alignment=TA_CENTER,
        textColor=colors.HexColor("#1e3a8a"), spaceAfter=8
    )
    heading_style = ParagraphStyle(
        "ResumeHeading", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=10.5, leading=13, textColor=colors.HexColor("#1e3a8a"),
        spaceBefore=9, spaceAfter=4, keepWithNext=True
    )
    body_style = ParagraphStyle(
        "ResumeBody", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=9, leading=12, spaceAfter=3
    )
    bullet_style = ParagraphStyle(
        "ResumeBullet", parent=body_style, leftIndent=12,
        firstLineIndent=-8, spaceAfter=2
    )

    story = []
    lines = resume_text.replace("\\r", "").split("\\n")
    first_nonempty_seen = False

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 3))
            continue

        safe_line = html.escape(line, quote=False)
        upper = line.upper().strip(": ")

        if not first_nonempty_seen:
            story.append(Paragraph(safe_line, title_style))
            first_nonempty_seen = True
        elif (
            len(line) <= 55
            and (line.isupper() or upper in {
                "SUMMARY", "PROFESSIONAL SUMMARY", "EDUCATION", "SKILLS",
                "TECHNICAL SKILLS", "PROJECTS", "EXPERIENCE",
                "CERTIFICATIONS", "ACHIEVEMENTS", "REVIEW NOTES",
                "CONTACT", "CAREER OBJECTIVE"
            })
        ):
            story.append(Paragraph(safe_line.rstrip(":"), heading_style))
            story.append(HRFlowable(
                width="100%", thickness=0.5,
                color=colors.HexColor("#d7deeb"), spaceAfter=4
            ))
        elif line.startswith(("-", "•", "*")):
            story.append(Paragraph("• " + html.escape(line[1:].strip(), quote=False), bullet_style))
        else:
            story.append(Paragraph(safe_line, body_style))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# ==========================================
# RESUME UPLOAD
# ==========================================

st.header("📄 Upload Your Resume")

uploaded_resume = st.file_uploader(
    "Upload your resume in PDF format",
    type=["pdf"]
)

current_resume_text = ""

if uploaded_resume is not None:
    current_resume_text = extract_resume_text(uploaded_resume)

    if current_resume_text:
        st.success("Resume uploaded and text extracted successfully.")
        with st.expander("Preview extracted resume text"):
            st.write(current_resume_text[:3000])
    else:
        st.warning(
            "No readable text found. This PDF may be scanned. "
            "For now, enter your skills manually."
        )


# ==========================================
# CANDIDATE PROFILE FORM
# ==========================================

st.header("👤 Candidate Profile")

with st.form("profile_form"):
    name = st.text_input("Your Name")
    qualification = st.selectbox(
        "Qualification",
        ["BCA", "B.Tech", "MCA", "B.Sc", "Other"]
    )
    skills_input = st.text_input(
        "Your Skills",
        value="Python, C++, Java, SQL, MySQL, PHP, HTML, CSS, Git, GitHub"
    )
    experience = st.selectbox(
        "Experience",
        ["Fresher", "Less than 1 year", "1-2 years", "3+ years"]
    )
    keyword = st.selectbox(
        "Job Category",
        [
            "Python", "Software Engineer", "Data Analyst",
            "Web Developer", "Machine Learning", "AI Developer",
            "Java", "Blockchain"
        ]
    )
    top_k = st.slider(
        "Number of jobs to display",
        min_value=3,
        max_value=20,
        value=10
    )

    submitted = st.form_submit_button("Find Matching Jobs")


# ==========================================
# SEARCH AND SAVE RESULTS IN SESSION STATE
# ==========================================

if submitted:
    manual_skills = [
        skill.strip()
        for skill in skills_input.split(",")
        if skill.strip()
    ]

    resume_text_for_search = current_resume_text
    resume_skills = detect_skills(resume_text_for_search)
    candidate_skills = normalize_skills(manual_skills + resume_skills)

    candidate_profile = (
        f"Name: {name}. "
        f"Qualification: {qualification}. "
        f"Experience: {experience}. "
        f"Skills: {', '.join(candidate_skills)}. "
        f"Interested in {keyword} jobs."
    )

    st.session_state.candidate_profile = candidate_profile
    st.session_state.candidate_skills = candidate_skills
    st.session_state.resume_text = resume_text_for_search
    st.session_state.search_keyword = keyword

    with st.spinner("Searching jobs and calculating semantic matches..."):
        jobs, total_count = fetch_jobs(keyword)

        ranked_results = []

        if jobs:
            df = pd.DataFrame(jobs)

            for column in [
                "title", "companyName", "description",
                "excerpt", "categories"
            ]:
                if column not in df.columns:
                    df[column] = ""

            for column in ["title", "companyName", "description", "excerpt"]:
                df[column] = df[column].fillna("")

            df["clean_description"] = df["description"].apply(clean_html)
            df["categories_text"] = df["categories"].apply(
                lambda value: " ".join(value)
                if isinstance(value, list)
                else str(value)
            )

            df["job_text"] = (
                df["title"].astype(str) + " "
                + df["companyName"].astype(str) + " "
                + df["categories_text"].astype(str) + " "
                + df["excerpt"].astype(str) + " "
                + df["clean_description"].astype(str)
            )

            candidate_embedding = model.encode(
                [candidate_profile],
                normalize_embeddings=True
            )

            job_embeddings = model.encode(
                df["job_text"].tolist(),
                normalize_embeddings=True
            )

            index = faiss.IndexFlatIP(job_embeddings.shape[1])
            index.add(np.asarray(job_embeddings, dtype="float32"))

            scores, indices = index.search(
                np.asarray(candidate_embedding, dtype="float32"),
                min(top_k, len(df))
            )

            for rank, idx in enumerate(indices[0]):
                job_data = dict(jobs[int(idx)])
                ranked_results.append({
                    "job_data": job_data,
                    "job_text": str(df.iloc[int(idx)]["job_text"]),
                    "similarity_score": max(float(scores[0][rank]), 0) * 100,
                    "rank": rank + 1
                })

        st.session_state.matching_results = ranked_results
        st.session_state.total_count = total_count


# ==========================================
# DISPLAY SAVED MATCHING RESULTS
# ==========================================

if st.session_state.matching_results:
    st.success(
        f"Found {len(st.session_state.matching_results)} recommended jobs "
        f"from this API response."
    )

    st.caption(
        f"API-reported total matching jobs: {st.session_state.total_count}. "
        "Only the first API page is currently searched."
    )

    st.header("💼 Recommended Jobs")

    for result in st.session_state.matching_results:
        job_data = result["job_data"]
        job_text = result["job_text"]
        rank = result["rank"]
        similarity_score = result["similarity_score"]

        matched, missing, coverage, detected = calculate_skill_match(
            st.session_state.candidate_skills,
            job_text
        )

        experience_status, experience_assessment = check_experience(job_text)
        location_status = check_location(
            job_data.get("locationRestrictions", [])
        )
        expiry_status = check_expiry(job_data.get("expiryDate"))
        salary = format_salary(job_data)

        employment = job_data.get("employmentType", "Not specified")
        seniority = job_data.get("seniority", "Not specified")

        if isinstance(seniority, list):
            seniority = ", ".join(seniority)

        company = job_data.get("companyName", "Company not specified")
        title = job_data.get("title", "Job title not specified")
        application_link = job_data.get("applicationLink", "")

        # Use a stable key for each job's analysis and button.
        job_key = str(
            job_data.get("guid")
            or job_data.get("id")
            or f"{company}-{title}-{rank}"
        )
        analysis_state_key = f"analysis_{job_key}"

        st.divider()

        with st.container(border=True):
            st.subheader(f"{rank}. {title}")
            st.write(f"**Company:** {company}")

            col1, col2 = st.columns(2)

            with col1:
                st.write(f"**Location:** {location_status}")
                st.write(f"**Employment:** {employment}")
                st.write(f"**Seniority:** {seniority}")

            with col2:
                st.write(f"**Salary:** {salary}")
                st.metric("Semantic Match Score", f"{similarity_score:.2f}%")

            st.write(f"**Listing Expiry:** {expiry_status}")

            if coverage is not None:
                st.write(f"**Skill Coverage:** {coverage:.1f}%")
                st.progress(int(coverage))
            else:
                st.write("**Skill Coverage:** Not enough skill information")

            st.write(
                "**Matched Skills:**",
                ", ".join(matched) if matched else "None detected"
            )
            st.write(
                "**Potential Missing Skills:**",
                ", ".join(missing) if missing else "None detected"
            )

            st.caption(
                "Skill coverage is based on detected keywords, "
                "not an official employer checklist."
            )

            st.write(f"**Experience Check:** {experience_status}")
            st.write(f"**Experience Assessment:** {experience_assessment}")

            with st.expander("📄 Full Job Description"):
                st.write(
                    clean_html(job_data.get("description", ""))
                    or "Description not available."
                )

            if application_link:
                st.link_button("Apply for this Job", application_link)
            else:
                st.warning("Application link not available.")

            st.subheader("🧠 AI Job Fit Analysis")
            st.caption(
                "Uses FAISS retrieval and Groq LLM to analyse "
                "the candidate profile against this job."
            )

            if st.button(
                "Generate AI Analysis",
                key=f"ai_analysis_button_{job_key}"
            ):
                with st.spinner(
                    "Retrieving relevant information and generating AI analysis..."
                ):
                    analysis = generate_ai_analysis(
                        st.session_state.resume_text,
                        job_text,
                        st.session_state.candidate_profile
                    )

                st.session_state[analysis_state_key] = analysis

            if analysis_state_key in st.session_state:
                st.markdown(st.session_state[analysis_state_key])

    st.divider()
    st.caption(
        "Important: Semantic scores are similarity estimates, "
        "not hiring probabilities. Verify expiry, eligibility, "
        "experience and location on the original listing."
    )

else:
    st.info(
        "Fill in your profile, upload your resume if available, "
        "and click Find Matching Jobs to get started."
    )



# ==========================================
# JOB-SPECIFIC AI RESUME OPTIMIZER
# ==========================================

if st.session_state.matching_results:
    st.divider()
    st.header("📝 AI Resume Optimizer")
    st.write(
        "Create an ATS-friendly resume draft tailored to one of your matched jobs. "
        "Review and edit the AI draft before downloading the PDF."
    )

    if not st.session_state.resume_text.strip():
        st.warning(
            "Upload a readable PDF resume and click **Find Matching Jobs** first. "
            "The optimizer uses your existing resume as its source of facts."
        )
    else:
        optimizer_labels = []
        optimizer_map = {}

        for item in st.session_state.matching_results:
            data = item["job_data"]
            label = (
                f'{item["rank"]}. {data.get("title", "Job title not specified")} '
                f'— {data.get("companyName", "Company not specified")}'
            )
            optimizer_labels.append(label)
            optimizer_map[label] = item

        selected_optimizer_job = st.selectbox(
            "Choose the job for your tailored resume",
            optimizer_labels,
            key="resume_optimizer_job"
        )

        selected_item = optimizer_map[selected_optimizer_job]
        selected_data = selected_item["job_data"]
        selected_job_text = selected_item["job_text"]
        selected_job_key = str(
            selected_data.get("guid")
            or selected_data.get("id")
            or f'{selected_data.get("companyName", "")}-{selected_data.get("title", "")}-{selected_item["rank"]}'
        )
        resume_state_key = f"optimized_resume_{selected_job_key}"

        st.caption(
            "The AI may improve wording and ordering, but it must not invent "
            "skills, experience, achievements or qualifications."
        )

        if st.button(
            "✨ Generate Job-Specific Resume",
            key=f"generate_resume_{selected_job_key}"
        ):
            with st.spinner("Analysing the job and tailoring your resume..."):
                generated_resume, generation_error = generate_job_specific_resume(
                    st.session_state.resume_text,
                    selected_job_text,
                    st.session_state.candidate_profile
                )

            if generation_error:
                st.error(generation_error)
            else:
                st.session_state[resume_state_key] = generated_resume
                st.success("Resume draft generated. Please review it carefully.")

        if resume_state_key in st.session_state:
            st.subheader("Review and edit your optimized resume")
            edited_resume = st.text_area(
                "Your resume draft (you can edit it before downloading)",
                value=st.session_state[resume_state_key],
                height=520,
                key=f"edited_resume_{selected_job_key}"
            )

            st.warning(
                "Before using this resume, verify every personal detail, skill, "
                "project, date and claim. Remove anything that is inaccurate."
            )

            if edited_resume.strip():
                try:
                    pdf_bytes = create_resume_pdf(edited_resume)
                    safe_company = re.sub(
                        r"[^A-Za-z0-9_-]+", "_",
                        str(selected_data.get("companyName", "Company"))
                    ).strip("_") or "Company"
                    st.download_button(
                        "⬇️ Download Optimized Resume PDF",
                        data=pdf_bytes,
                        file_name=f"JobMatch_AI_Resume_{safe_company}.pdf",
                        mime="application/pdf",
                        key=f"download_resume_{selected_job_key}"
                    )
                except Exception as error:
                    st.error(f"Could not create the PDF: {error}")


# ==========================================
# FOOTER
# ==========================================

st.divider()
st.caption(
    "JobMatch AI | Built with Python, Streamlit, "
    "Sentence Transformers, FAISS, Groq LLM and RAG."
)
