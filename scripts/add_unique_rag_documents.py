
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "documents"

EXTRA_DOCS = {
    "hr": [
        ("overtime_policy", "Overtime Policy",
         "Overtime must be approved by the reporting manager before work begins. Employees should record actual additional hours in the attendance system. HR reviews overtime records monthly. Compensation or time off is handled according to the applicable employment policy."),

        ("employee_exit_process", "Employee Exit Process",
         "Employees leaving the organization must submit formal notice and complete the exit checklist. Managers coordinate knowledge transfer and asset return. IT disables system access according to the approved exit schedule. HR conducts an exit discussion and processes final documentation.")
    ],
    "sales": [
        ("key_account_management", "Key Account Management",
         "Key accounts receive documented account plans covering business objectives, decision makers, renewal dates, revenue opportunities, and service risks. Account managers review these plans quarterly with sales leadership."),

        ("sales_pipeline_review", "Sales Pipeline Review",
         "Sales managers review open opportunities every week. Each opportunity should have a value, sales stage, expected closure date, next action, and responsible owner. Stalled opportunities require an updated recovery plan.")
    ],
    "customer_support": [
        ("knowledge_base_maintenance", "Support Knowledge Base Maintenance",
         "Support team leads review knowledge articles quarterly. Articles should include a clear title, issue description, resolution steps, applicable products, and review date. Outdated instructions must be corrected or archived."),

        ("service_outage_communication", "Service Outage Communication",
         "During a confirmed service outage, the incident owner prepares customer updates describing the affected service, known impact, workaround if available, and next update time. Unverified recovery estimates must not be communicated as confirmed.")
    ],
    "finance": [
        ("vendor_reconciliation", "Vendor Reconciliation Procedure",
         "Finance compares vendor statements with recorded invoices and payments. Differences are investigated using invoice references, payment records, and credit notes. Unresolved discrepancies are documented and escalated to the finance manager."),

        ("procurement_approval", "Procurement Approval Procedure",
         "Purchase requests must include the business purpose, estimated cost, supplier details, and budget owner. Approval is required before a purchase commitment is made. Exceptions must be documented.")
    ],
    "recruitment": [
        ("interview_process", "Candidate Interview Process",
         "Recruiters coordinate structured interviews based on role requirements. Interviewers assess relevant skills, experience, communication, and problem-solving using consistent criteria. Feedback should be recorded promptly and supported by interview evidence."),

        ("candidate_data_handling", "Candidate Data Handling Policy",
         "Candidate resumes and interview records are confidential recruitment information. Access is limited to authorized hiring participants. Candidate information must be retained and disposed of according to the organization's approved data retention policy.")
    ]
}


def main():
    created = 0

    for category, documents in EXTRA_DOCS.items():
        folder = DOCS / category
        folder.mkdir(parents=True, exist_ok=True)

        for filename, title, content in documents:
            path = folder / f"{filename}.txt"

            if path.exists():
                print("Skipped existing:", path.name)
                continue

            path.write_text(
                f"{title}\n\n{content}\n",
                encoding="utf-8"
            )
            created += 1
            print("Created:", path)

    print("\nAdditional unique documents created:", created)


if __name__ == "__main__":
    main()
