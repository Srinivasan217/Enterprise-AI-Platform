
import ast
import operator
from pathlib import Path

from src.rag.hybrid_search import HybridSearch


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

CHURN_MODEL_PATH = (
    ROOT / "models" / "classification" / "best_churn_model.joblib"
)

TICKET_MODEL_PATH = (
    ROOT / "models" / "classification" / "ticket_classifier.joblib"
)

CHURN_METADATA_PATH = (
    ROOT / "artifacts" / "ml" / "churn_model_metadata.json"
)

# Tools that require human approval before execution.
APPROVAL_REQUIRED = {"draft_email"}

# Tool registry
TOOL_REGISTRY = {}


def register_tool(name, description, risk, function):
    """Register a tool with its description and risk level."""

    TOOL_REGISTRY[name] = {
        "name": name,
        "description": description,
        "risk": risk,
        "function": function,
        "requires_approval": name in APPROVAL_REQUIRED,
    }


# --------------------------------------------------
# TOOL 1: SEARCH ENTERPRISE DOCUMENTS
# --------------------------------------------------

def search_documents(query: str):
    """Search the enterprise knowledge base."""

    if not query or len(query.strip()) < 3:
        raise ValueError("Search query must contain at least 3 characters.")

    search_engine = HybridSearch()

    results = search_engine.search(
        query=query.strip(),
        top_k=5,
    )

    return {
        "tool": "search_documents",
        "results": results,
    }


# --------------------------------------------------
# TOOL 2: PREDICT CUSTOMER CHURN
# --------------------------------------------------

def predict_churn(
    age: float,
    country: str,
    region: str,
    subscription_type: str,
    monthly_spend: float,
    signup_date: str,
):
    """Predict churn using the existing trained model."""

    import json
    import joblib
    import pandas as pd

    if not CHURN_MODEL_PATH.exists():
        raise FileNotFoundError("Churn model not found.")

    if not CHURN_METADATA_PATH.exists():
        raise FileNotFoundError("Churn metadata not found.")

    model = joblib.load(CHURN_MODEL_PATH)

    with open(CHURN_METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    customers_path = ROOT / "data" / "processed" / "customers_clean.csv"

    customers = pd.read_csv(customers_path)

    reference_date = pd.to_datetime(
        customers["signup_date"]
    ).max()

    signup = pd.to_datetime(signup_date, errors="raise")

    tenure_days = (reference_date - signup).days

    if tenure_days < 0:
        raise ValueError("Signup date is later than the training reference date.")

    feature_values = {
        "age": age,
        "country": country,
        "region": region,
        "subscription_type": subscription_type,
        "monthly_spend": monthly_spend,
        "capital": None,
        "world_region": None,
        "population": None,
        "tenure_days": tenure_days,
    }

    features = metadata["features"]

    input_data = pd.DataFrame(
        [[feature_values.get(feature) for feature in features]],
        columns=features,
    )

    prediction = int(model.predict(input_data)[0])

    probabilities = model.predict_proba(input_data)[0]

    classes = list(model.classes_)

    churn_probability = float(
        probabilities[classes.index(1)]
    )

    return {
        "prediction": prediction,
        "prediction_label": (
            "Churn" if prediction == 1 else "No Churn"
        ),
        "churn_probability": round(churn_probability, 4),
        "tenure_days": tenure_days,
        "model_name": metadata.get("best_model", "Unknown"),
        "warning": (
            "Some enrichment features were unavailable during training."
        ),
    }


# --------------------------------------------------
# TOOL 3: CLASSIFY SUPPORT TICKET
# --------------------------------------------------

def classify_ticket(ticket_text: str):
    """Classify a customer support ticket."""

    import joblib

    if not ticket_text or not ticket_text.strip():
        raise ValueError("Ticket text cannot be empty.")

    if not TICKET_MODEL_PATH.exists():
        raise FileNotFoundError("Ticket classification model not found.")

    model = joblib.load(TICKET_MODEL_PATH)

    probabilities = model.predict_proba([ticket_text])[0]

    classes = model.classes_

    best_index = int(probabilities.argmax())

    return {
        "predicted_category": str(classes[best_index]),
        "confidence": round(float(probabilities[best_index]), 4),
        "probabilities": {
            str(category): round(float(probability), 4)
            for category, probability in zip(classes, probabilities)
        },
        "model_name": "TF-IDF + Logistic Regression",
    }


# --------------------------------------------------
# TOOL 4: ANALYZE DOCUMENT TEXT
# --------------------------------------------------

def analyze_document(document_text: str):
    """Analyze extracted document text using the existing rule-based analyzer."""

    from src.document_analyzer.analyzer import CandidateAnalysis

    if not document_text or len(document_text.strip()) < 20:
        raise ValueError("Document text is too short to analyze.")

    # Do not accept arbitrary file paths or execute uploaded content.
    text = document_text.strip()

    return {
        "document_length": len(text),
        "document_preview": text[:1500],
        "analysis_status": "Text received and validated",
        "note": (
            "This tool validates extracted text. "
            "The file-upload endpoint remains the full resume analysis workflow."
        ),
    }


# --------------------------------------------------
# TOOL 5: SAFE CALCULATOR
# --------------------------------------------------

_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_evaluate(node):
    """Evaluate only explicitly permitted arithmetic expressions."""

    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value

    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
        left = _safe_evaluate(node.left)
        right = _safe_evaluate(node.right)

        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("Exponent is too large.")

        result = _ALLOWED_OPERATORS[type(node.op)](left, right)

        if abs(result) > 1e100:
            raise ValueError("Calculation result is too large.")

        return result

    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](
            _safe_evaluate(node.operand)
        )

    raise ValueError("Only basic arithmetic expressions are allowed.")


def calculate(expression: str):
    """Perform safe arithmetic without eval or exec."""

    if not expression or len(expression) > 200:
        raise ValueError("Invalid calculation expression.")

    tree = ast.parse(expression, mode="eval")

    result = _safe_evaluate(tree.body)

    return {
        "expression": expression,
        "result": result,
    }


# --------------------------------------------------
# TOOL 6: DRAFT EMAIL
# --------------------------------------------------

def draft_email(to: str, subject: str, body: str):
    """Create an email draft. Does not send an email."""

    if not to or "@" not in to:
        raise ValueError("A valid recipient email address is required.")

    if not subject or not subject.strip():
        raise ValueError("Email subject cannot be empty.")

    if not body or not body.strip():
        raise ValueError("Email body cannot be empty.")

    return {
        "status": "draft_created",
        "recipient": to,
        "subject": subject,
        "body": body,
        "message": "Draft prepared. No email was sent.",
    }


# --------------------------------------------------
# REGISTER ALL SIX TOOLS
# --------------------------------------------------

register_tool(
    "search_documents",
    "Search enterprise documents and retrieve relevant information.",
    "READ",
    search_documents,
)

register_tool(
    "predict_churn",
    "Predict customer churn using the trained churn model.",
    "READ",
    predict_churn,
)

register_tool(
    "classify_ticket",
    "Classify a customer support ticket.",
    "READ",
    classify_ticket,
)

register_tool(
    "analyze_document",
    "Validate and inspect extracted document text.",
    "READ",
    analyze_document,
)

register_tool(
    "calculate",
    "Perform safe mathematical calculations.",
    "READ",
    calculate,
)

register_tool(
    "draft_email",
    "Prepare an email draft. Human approval is required before execution.",
    "SEND",
    draft_email,
)


# --------------------------------------------------
# TOOL EXECUTION
# --------------------------------------------------

def execute_tool(tool_name: str, action_input: dict):
    """Validate tool selection and execute registered tools."""

    if tool_name not in TOOL_REGISTRY:
        raise ValueError(f"Unknown tool: {tool_name}")

    if not isinstance(action_input, dict):
        raise ValueError("Tool input must be a JSON object.")

    tool = TOOL_REGISTRY[tool_name]

    if tool["requires_approval"]:
        return {
            "status": "approval_required",
            "tool_name": tool_name,
            "action_input": action_input,
            "message": "Human approval is required before execution.",
        }

    result = tool["function"](**action_input)

    return {
        "status": "success",
        "tool_name": tool_name,
        "result": result,
    }


def get_tool_schemas():
    """Return tool descriptions for the agent planner."""

    return [
        {
            "name": tool["name"],
            "description": tool["description"],
            "risk": tool["risk"],
            "requires_approval": tool["requires_approval"],
        }
        for tool in TOOL_REGISTRY.values()
    ]
