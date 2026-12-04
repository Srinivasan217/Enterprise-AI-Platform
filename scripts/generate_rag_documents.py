
from pathlib import Path
import csv
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "documents"

CONTENT = {
    "hr": [
        ("annual_leave_policy", "Annual Leave Policy",
         "Employees receive 20 days of annual leave per calendar year. Leave requests must be submitted through the HR portal at least five working days before the planned absence. Manager approval is required. Unused leave may be carried forward up to five days, subject to company policy."),
        ("sick_leave_policy", "Sick Leave Policy",
         "Employees receive 10 sick leave days annually. Employees should notify their manager as soon as possible when unable to work. Medical documentation may be requested for absences exceeding three consecutive working days."),
        ("casual_leave_policy", "Casual Leave Policy",
         "Employees receive six casual leave days annually. Casual leave is intended for personal matters and short-notice needs. Employees should notify their manager and obtain approval wherever practical."),
        ("work_from_home_policy", "Work From Home Policy",
         "Eligible employees may request remote work with manager approval. Employees must remain available during agreed working hours, protect company information, and attend required meetings."),
        ("attendance_policy", "Attendance Policy",
         "Employees are expected to follow assigned working hours. Late arrivals and unexpected absences must be communicated to the reporting manager. Repeated attendance issues may be reviewed by HR."),
        ("onboarding_policy", "Employee Onboarding Policy",
         "New employees complete identity verification, policy acknowledgement, system access setup, and role-specific orientation. Managers should assign a buddy and review progress during the first 30 days."),
        ("performance_review", "Performance Review Process",
         "Performance reviews take place twice each year. Reviews consider objectives, quality of work, collaboration, communication, and development goals. Employees may provide self-assessments."),
        ("employee_grievance", "Employee Grievance Procedure",
         "Employees may raise workplace concerns with their manager or HR. HR records the concern, reviews relevant information, and communicates the next steps confidentially."),
        ("training_policy", "Employee Training Policy",
         "Employees may request job-related training through their manager. Training requests are evaluated based on role relevance, business need, availability, and budget."),
        ("travel_policy", "Employee Travel Policy",
         "Business travel requires manager approval before booking. Employees should select reasonable travel options and submit receipts with expense claims within 10 working days.")
    ],
    "sales": [
        ("sales_process", "Sales Process Guide",
         "The sales process includes lead qualification, discovery, proposal preparation, negotiation, closure, and follow-up. Sales representatives must maintain accurate CRM records."),
        ("sales_targets", "Sales Target Policy",
         "Quarterly sales targets are assigned by region and role. Managers review progress monthly and provide coaching where performance is below target."),
        ("lead_management", "Lead Management Procedure",
         "New leads should be entered into the CRM with contact information, source, business requirement, and follow-up date. Duplicate leads should be merged."),
        ("sales_forecasting", "Sales Forecasting Guidelines",
         "Sales forecasts use opportunity value, deal stage, expected closure date, and historical conversion rates. Forecasts should be updated weekly."),
        ("discount_policy", "Sales Discount Approval Policy",
         "Discounts up to five percent may be approved by the sales manager. Discounts above five percent require approval from the regional sales head."),
        ("customer_retention", "Customer Retention Strategy",
         "Account managers should review customer satisfaction, renewal dates, product usage, and unresolved issues. At-risk accounts require a documented recovery plan."),
        ("regional_sales", "Regional Sales Operations",
         "Regional managers monitor revenue, pipeline health, conversion rates, and customer acquisition. Monthly reports should identify trends and operational risks."),
        ("sales_commission", "Sales Commission Guidelines",
         "Sales commissions are calculated using eligible closed revenue and the approved compensation plan. Adjustments and cancellations are handled according to finance rules."),
        ("crm_data_quality", "CRM Data Quality Policy",
         "Sales staff must maintain complete and accurate account, contact, opportunity, and activity records. Managers conduct periodic quality reviews."),
        ("sales_escalation", "Sales Escalation Procedure",
         "Pricing disputes, contract exceptions, and major customer concerns should be escalated to the sales manager. Significant commercial exceptions require leadership approval.")
    ],
    "customer_support": [
        ("ticket_priority", "Support Ticket Priority Policy",
         "Critical tickets affect major business operations and require immediate escalation. High priority tickets affect important functions. Normal tickets are handled in the standard queue."),
        ("response_sla", "Customer Support Response SLA",
         "The target first response time is one hour for critical tickets, four business hours for high-priority tickets, and one business day for normal tickets."),
        ("refund_policy", "Customer Refund Policy",
         "Refund requests must include the order reference and reason. Support verifies eligibility against the purchase terms and escalates exceptions to the finance team."),
        ("complaint_handling", "Customer Complaint Handling",
         "Support staff should acknowledge complaints, collect relevant details, investigate the issue, communicate progress, and document the resolution."),
        ("account_access", "Account Access Troubleshooting",
         "For account access issues, verify the customer's identity before initiating password reset or account recovery. Never request or record a customer's password."),
        ("technical_escalation", "Technical Issue Escalation",
         "Issues requiring engineering investigation should include reproduction steps, affected service, error messages, customer impact, and relevant timestamps."),
        ("support_quality", "Support Quality Standards",
         "Support responses should be accurate, professional, concise, and empathetic. Agents must avoid unsupported promises and document customer interactions."),
        ("customer_feedback", "Customer Feedback Procedure",
         "Customer feedback is categorized by product, service, usability, and support experience. Recurring issues are shared with the relevant business team."),
        ("data_privacy", "Customer Data Privacy Procedure",
         "Customer information must only be accessed for legitimate business purposes. Sensitive information should not be included in unnecessary ticket notes."),
        ("ticket_closure", "Ticket Resolution and Closure",
         "Before closing a ticket, confirm the resolution, record actions taken, and communicate the outcome. Reopened tickets should retain their previous history.")
    ],
    "finance": [
        ("expense_policy", "Employee Expense Policy",
         "Business expenses must be reasonable, supported by receipts, and submitted within 10 working days. Personal expenses are not reimbursable."),
        ("invoice_processing", "Invoice Processing Procedure",
         "Supplier invoices must include supplier details, invoice number, date, purchase reference, and itemized amounts. Finance verifies the details before payment approval."),
        ("budget_control", "Department Budget Control",
         "Department managers monitor spending against approved budgets. Material variances require an explanation and may require additional authorization."),
        ("payment_approval", "Payment Approval Policy",
         "Payments require appropriate supporting documentation and approval according to the company's authorization matrix. Payment details should be independently verified."),
        ("financial_reporting", "Monthly Financial Reporting",
         "Monthly reports summarize revenue, operating expenses, outstanding invoices, cash flow, and budget variances. Finance reviews unusual movements before publication.")
    ]
}


def create_txt(path, title, content):
    path.write_text(f"{title}\n\n{content}\n", encoding="utf-8")


def create_docx(path, title, content):
    doc = Document()
    doc.add_heading(title, level=1)
    doc.add_paragraph(content)
    doc.add_paragraph("Document type: Internal business reference")
    doc.save(path)


def create_pdf(path, title, content):
    styles = getSampleStyleSheet()
    story = [
        Paragraph(title, styles["Title"]),
        Spacer(1, 18),
        Paragraph(content, styles["BodyText"]),
        Spacer(1, 18),
        Paragraph("Document type: Internal business reference", styles["Italic"])
    ]
    SimpleDocTemplate(str(path), pagesize=A4).build(story)


def main():
    created = 0

    for category, documents in CONTENT.items():
        folder = DOCS / category
        folder.mkdir(parents=True, exist_ok=True)

        for filename, title, content in documents:
            create_txt(folder / f"{filename}.txt", title, content)
            create_docx(folder / f"{filename}.docx", title, content)
            create_pdf(folder / f"{filename}.pdf", title, content)
            created += 3

    # Five structured finance records in CSV format.
    finance_folder = DOCS / "finance"
    csv_path = finance_folder / "expense_categories.csv"

    rows = [
        ["category", "description", "approval_required"],
        ["Travel", "Approved business travel", "Yes"],
        ["Meals", "Business meals with receipts", "Yes"],
        ["Software", "Approved business software", "Yes"],
        ["Training", "Role-related employee training", "Yes"],
        ["Office Supplies", "Standard office materials", "Yes"]
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerows(rows)

    print("=" * 55)
    print("RAG DOCUMENT GENERATION COMPLETE")
    print("=" * 55)
    print("New documents generated:", created + 1)
    print("Text files:", 35)
    print("DOCX files:", 35)
    print("PDF files:", 35)
    print("CSV files:", 1)
    print("Output folder:", DOCS)


if __name__ == "__main__":
    main()
