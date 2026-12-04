
from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "documents" / "recruitment"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESUMES = [
    {
        "filename": "resume_data_analyst",
        "name": "Alex Morgan",
        "email": "alex.morgan@example.com",
        "role": "Data Analyst",
        "skills": "Python, SQL, Excel, Power BI, Pandas, Statistics",
        "experience": "3 years as a Data Analyst. Built dashboards and automated reports.",
        "education": "Bachelor of Science in Statistics, 2021",
        "summary": "Experienced in business reporting and data visualization."
    },
    {
        "filename": "resume_python_developer",
        "name": "Jordan Lee",
        "email": "jordan.lee@example.com",
        "role": "Python Developer",
        "skills": "Python, FastAPI, Django, PostgreSQL, REST APIs, Git",
        "experience": "4 years developing backend applications and REST APIs.",
        "education": "Bachelor of Computer Applications, 2020",
        "summary": "Backend developer experienced in scalable Python applications."
    },
    {
        "filename": "resume_ml_engineer",
        "name": "Taylor Smith",
        "email": "taylor.smith@example.com",
        "role": "Machine Learning Engineer",
        "skills": "Python, Scikit-learn, PyTorch, NLP, Pandas, TensorFlow",
        "experience": "5 years building machine learning models and NLP applications.",
        "education": "Master of Science in Computer Science, 2020",
        "summary": "Machine learning engineer focused on predictive modeling."
    },
    {
        "filename": "resume_hr_executive",
        "name": "Casey Brown",
        "email": "casey.brown@example.com",
        "role": "HR Executive",
        "skills": "Recruitment, Employee Relations, Excel, HR Operations",
        "experience": "2 years coordinating recruitment and employee onboarding.",
        "education": "Bachelor of Business Administration, 2022",
        "summary": "HR professional experienced in recruitment and employee operations."
    },
    {
        "filename": "resume_business_analyst",
        "name": "Riley Wilson",
        "email": "riley.wilson@example.com",
        "role": "Business Analyst",
        "skills": "SQL, Excel, Power BI, Requirements Analysis, Agile",
        "experience": "3 years gathering requirements and preparing business reports.",
        "education": "Bachelor of Commerce, 2021",
        "summary": "Business analyst experienced in business intelligence reporting."
    }
]


def build_text(resume):
    return "\n".join([
        f"Name: {resume['name']}",
        f"Email: {resume['email']}",
        f"Target Role: {resume['role']}",
        f"Professional Summary: {resume['summary']}",
        f"Skills: {resume['skills']}",
        f"Experience: {resume['experience']}",
        f"Education: {resume['education']}",
    ])


def save_txt(filename, content):
    (OUTPUT_DIR / f"{filename}.txt").write_text(
        content,
        encoding="utf-8"
    )


def save_docx(filename, content):
    document = Document()
    document.add_heading("Resume", 0)

    for line in content.splitlines():
        document.add_paragraph(line)

    document.save(OUTPUT_DIR / f"{filename}.docx")


def save_pdf(filename, content):
    path = OUTPUT_DIR / f"{filename}.pdf"
    pdf = canvas.Canvas(str(path), pagesize=A4)

    width, height = A4
    y = height - 60

    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(50, y, "Resume")
    y -= 35

    pdf.setFont("Helvetica", 10)

    for line in content.splitlines():
        pdf.drawString(50, y, line[:100])
        y -= 22

    pdf.save()


def main():
    print("Generating sample recruitment documents...")

    for resume in RESUMES:
        content = build_text(resume)
        filename = resume["filename"]

        save_txt(filename, content)
        save_docx(filename, content)
        save_pdf(filename, content)

    print("Resume profiles:", len(RESUMES))
    print("Files generated:", len(RESUMES) * 3)
    print("Output:", OUTPUT_DIR)
    print("Generation completed successfully.")


if __name__ == "__main__":
    main()
