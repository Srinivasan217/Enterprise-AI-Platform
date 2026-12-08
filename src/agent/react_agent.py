
import json
import os
import uuid

from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

from src.database.connection import SessionLocal
from src.database.models import (
    AgentRun,
    AgentStep,
    AgentApproval,
    AgentAuditLog,
    Message,
)
from src.agent.tools import execute_tool, APPROVAL_REQUIRED


# --------------------------------------------------
# NVIDIA CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)

API_KEY = os.getenv("NVIDIA_API_KEY")

MODEL = os.getenv(
    "NVIDIA_MODEL",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
)

API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

MAX_ITERATIONS = 10
MAX_HISTORY_MESSAGES = 10
NVIDIA_TIMEOUT_SECONDS = 120


# --------------------------------------------------
# TOOL DEFINITIONS
# --------------------------------------------------

TOOL_DESCRIPTIONS = {
    "search_documents": {
        "description": "Search company documents and policies.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    "predict_churn": {
        "description": "Predict customer churn from customer details.",
        "parameters": {
            "type": "object",
            "properties": {
                "age": {"type": "integer"},
                "country": {"type": "string"},
                "region": {"type": "string"},
                "subscription_type": {"type": "string"},
                "monthly_spend": {"type": "number"},
                "signup_date": {"type": "string"},
            },
            "required": [
                "age",
                "country",
                "region",
                "subscription_type",
                "monthly_spend",
                "signup_date",
            ],
        },
    },
    "classify_ticket": {
        "description": "Classify a customer support ticket.",
        "parameters": {
            "type": "object",
            "properties": {
                "ticket_text": {"type": "string"},
            },
            "required": ["ticket_text"],
        },
    },
    "analyze_document": {
        "description": "Validate and inspect document text.",
        "parameters": {
            "type": "object",
            "properties": {
                "document_text": {"type": "string"},
            },
         "required": ["document_text"],
        },
    },
    "calculate": {
        "description": "Perform safe arithmetic calculations.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string"},
            },
            "required": ["expression"],
        },
    },
    "draft_email": {
        "description": "Prepare an email draft. Human approval is required.",
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string"},
                "subject": {"type": "string"},
                "body": {"type": "string"},
            },
            "required": ["to", "subject", "body"],
        },
    },
}


# --------------------------------------------------
# DATABASE HELPERS
# --------------------------------------------------

def write_audit(db, run_id, event_type, details, actor="agent"):
    """Add an audit event to the current database transaction."""
    db.add(
        AgentAuditLog(
            run_id=run_id,
            actor=actor,
            event_type=event_type,
            details=json.dumps(details, default=str),
        )
    )


def save_step(
    db,
    run_id,
    step_number,
    step_type,
    tool_name=None,
    action_input=None,
    action_output=None,
    status="success",
    error_message=None,
):
    """Save one agent execution step."""
    db.add(
        AgentStep(
            run_id=run_id,
            step_number=step_number,
            step_type=step_type,
            tool_name=tool_name,
            action_input=(
                json.dumps(action_input, default=str)
                if action_input is not None
                else None
            ),
            action_output=(
                json.dumps(action_output, default=str)
                if action_output is not None
                else None
            ),
            status=status,
            error_message=error_message,
        )
    )


# --------------------------------------------------
# NVIDIA REQUEST
# --------------------------------------------------

def call_nvidia(messages):
    """Send the current conversation to the NVIDIA chat-completions API."""
    if not API_KEY:
        raise ValueError("NVIDIA_API_KEY is missing from .env")

    response = requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 1200,
            "reasoning_budget": 0,
            "stream": False,
        },
        timeout=NVIDIA_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    data = response.json()

    try:
        content = data["choices"][0]["message"].get("content")
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(
            "NVIDIA returned a response with an unexpected structure."
        ) from exc

    if not isinstance(content, str) or not content.strip():
        raise ValueError("NVIDIA returned an empty response.")

    return content.strip(), data.get("usage") or {}


# --------------------------------------------------
# JSON RESPONSE PARSER
# --------------------------------------------------


def parse_agent_response(content):
    """Parse JSON responses and safely handle plain-text final answers."""

    if not isinstance(content, str) or not content.strip():
        raise ValueError("NVIDIA returned an empty response.")

    content = content.strip()

    # Remove Markdown code fences when present.
    if content.startswith("```"):
        lines = content.splitlines()

        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        content = "\n".join(lines).strip()

    # First, try parsing the complete response as JSON.
    try:
        result = json.loads(content)

    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        result = None

        # Try extracting a JSON object from surrounding text.
        for position, character in enumerate(content):
            if character == "{":
                try:
                    result, _ = decoder.raw_decode(
                        content[position:]
                    )
                    break
                except json.JSONDecodeError:
                    continue

        # NVIDIA sometimes ignores the JSON instruction and
        # returns a normal text answer instead.
        if result is None:
            if "{" not in content and "}" not in content:
                return {
                    "type": "final",
                    "answer": content,
                }

            raise ValueError(
                "NVIDIA returned malformed JSON."
            )

    if not isinstance(result, dict):
        raise ValueError(
            "Agent response must be a JSON object."
        )

    return result

# --------------------------------------------------
# REACT AGENT
# --------------------------------------------------

def run_agent(
    user_input,
    conversation_id=None,
    user_id="default-user",
    history=None,
    conversation_summary=None,
):
    """
    Execute the ReAct agent.

    Supported response types:
      - final
      - tool_call

    Internal model reasoning is not returned to the user.
    """

    if not isinstance(user_input, str) or not user_input.strip():
        raise ValueError("User input cannot be empty.")

    run_id = str(uuid.uuid4())
    db = SessionLocal()

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0

    try:
        # --------------------------------------------------
        # CREATE AGENT RUN
        # --------------------------------------------------

        run_record = AgentRun(
            run_id=run_id,
            conversation_id=conversation_id,
            user_id=user_id,
            user_input=user_input,
            status="running",
            iterations=0,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            estimated_cost_usd=0.0,
        )

        db.add(run_record)

        if conversation_id:
            db.add(
                Message(
                    conversation_id=conversation_id,
                    role="user",
                    content=user_input,
                )
            )

        write_audit(
            db,
            run_id,
            "run_started",
            {"user_input": user_input},
            actor=user_id,
        )

        db.commit()
        # --------------------------------------------------
        # BUILD MODEL MESSAGES
        # --------------------------------------------------

        messages = [
            {
                "role": "system",
                "content": (
                    "You are an enterprise AI operations agent.\n\n"

                    "CONVERSATION MEMORY RULES:\n"
                    "1. Use previous conversation messages and the "
                    "conversation summary to understand the user.\n"
                    "2. When the user asks about something they previously "
                    "shared, answer from conversation history first.\n"
                    "3. Do not call search_documents for information "
                    "already available in conversation history.\n"
                    "4. For questions about the user's project, previous "
                    "instructions, preferences, or earlier messages, "
                    "check conversation context first.\n"
                    "5. Use search_documents only when the answer requires "
                    "company documents or policies.\n"
                    "6. Never invent missing information.\n\n"

                    "TOOL RULES:\n"
                    "Use available tools when a task requires calculation, "
                    "document search, prediction, classification, or "
                    "document analysis.\n"
                    "Never invent tool results.\n"
                    "Never execute tools that are not in the registry.\n"
                    "A draft_email action requires human approval.\n"
                    "Do not reveal private chain-of-thought.\n\n"

                    "OUTPUT FORMAT:\n"
                    "Return only valid JSON.\n"
                    "For a tool call, use:\n"
                    '{"type":"tool_call",'
                    '"tool_name":"search_documents",'
                    '"action_input":{"query":"your search question"}}\n\n'
                    "For a final answer, use:\n"
                    '{"type":"final","answer":"your answer"}\n\n'

                    "When calling a tool, provide all required arguments "
                    "inside action_input. Never use an empty action_input "
                    "when the selected tool requires arguments.\n\n"

                    "Available tools:\n"
                    + json.dumps(TOOL_DESCRIPTIONS)
                ),
            }
        ]

        if conversation_summary:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "Previous conversation summary for context:\n"
                        + str(conversation_summary)
                    ),
                }
            )
        if history:
            messages.extend(history[-MAX_HISTORY_MESSAGES:])

        messages.append(
            {
                "role": "user",
                "content": user_input,
            }
        )
        # Track evidence available to this conversation only.
        tool_evidence = []
        # --------------------------------------------------
        # REACT LOOP
        # --------------------------------------------------

        for iteration in range(1, MAX_ITERATIONS + 1):
            run_record.iterations = iteration
            db.commit()

            # --------------------------------------------------
            # CALL NVIDIA AND PARSE ITS RESPONSE
            # --------------------------------------------------

            try:
                content, usage = call_nvidia(messages)

                prompt_tokens = int(usage.get("prompt_tokens", 0))
                completion_tokens = int(
                    usage.get("completion_tokens", 0)
                )
                tokens = int(usage.get("total_tokens", 0))

                total_prompt_tokens += prompt_tokens
                total_completion_tokens += completion_tokens
                total_tokens += tokens

                run_record.prompt_tokens = total_prompt_tokens
                run_record.completion_tokens = total_completion_tokens
                run_record.total_tokens = total_tokens

                db.commit()
                print("\n========== NVIDIA RAW AGENT RESPONSE ==========")
                print(repr(content))
                print("========== END NVIDIA RAW RESPONSE ============\n")

                decision = parse_agent_response(content)
            except Exception as exc:
                # Record the failed model response. The outer exception
                # handler below will mark the run failed and write the
                # run_failed audit event.
                save_step(
                    db,
                    run_id,
                    iteration,
                    "model_response",
                    status="error",
                    error_message=str(exc),
                )
                db.commit()
                raise

            response_type = decision.get("type")


            # --------------------------------------------------
            # FINAL ANSWER
            # --------------------------------------------------

            if response_type == "final":
                answer = str(decision.get("answer", "")).strip()

                # --------------------------------------------------
                # PROJECT NAME EVIDENCE CHECK
                # --------------------------------------------------

                project_name_question = (
                    "project" in user_input.lower()
                    and any(
                        phrase in user_input.lower()
                        for phrase in (
                            "what is the name",
                            "what's the name",
                            "project name",
                            "name of my project",
                        )
                    )
                )

                if project_name_question:
                    available_context = (
                        str(conversation_summary or "")
                        + "\n"
                        + json.dumps(history or [], default=str)
                        + "\n"
                        + "\n".join(tool_evidence)
                    ).lower()

                    evidence_patterns = (
                        "my project is",
                        "project name is",
                        "project is called",
                        "project name:",
                        "project:",
                    )

                    has_project_evidence = any(
                        phrase in available_context
                        for phrase in evidence_patterns
                    )

                    if not has_project_evidence:
                        answer = (
                            "I don't have enough information in this "
                            "conversation to identify your project name."
                        )

                if not answer:
                    answer = (
                        "The agent could not produce a final answer."
                    )

                save_step(
                    db,
                    run_id,
                    iteration,
                    "final_answer",
                    action_output={"answer": answer},
                )

                run_record.final_output = answer
                run_record.status = "completed"
                run_record.updated_at = datetime.now(timezone.utc)

                if conversation_id:
                    db.add(
                        Message(
                            conversation_id=conversation_id,
                            role="assistant",
                            content=answer,
                        )
                    )

                write_audit(
                    db,
                    run_id,
                    "run_completed",
                    {"iterations": iteration},
                )

                db.commit()

                return {
                    "run_id": run_id,
                    "status": "completed",
                    "answer": answer,
                    "iterations": iteration,
                    "total_tokens": total_tokens,
                }


            # --------------------------------------------------
            # TOOL CALL
            # --------------------------------------------------

            if response_type == "tool_call":
                tool_name = decision.get("tool_name")
                action_input = decision.get("action_input", {})
                # --------------------------------------------------
                # RECOVER MISSING SEARCH QUERY
                # --------------------------------------------------

                if not isinstance(action_input, dict):
                    action_input = {}

                if (
                    tool_name == "search_documents"
                    and not str(action_input.get("query", "")).strip()
                ):
                    action_input = {
                        "query": user_input.strip()
                    }
                # Validate the tool name.
                if tool_name not in TOOL_DESCRIPTIONS:
                    observation = {
                        "error": "Unknown tool. Select a registered tool."
                    }

                    save_step(
                        db,
                        run_id,
                        iteration,
                        "tool_call",
                        tool_name=str(tool_name),
                        action_input=action_input,
                        action_output=observation,
                        status="error",
                        error_message="Unknown tool",
                    )

                    messages.append(
                        {
                            "role": "assistant",
                            "content": content,
                        }
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Tool observation: "
                                + json.dumps(observation)
                            ),
                        }
                    )
                    db.commit()

                    continue
                 # Validate action_input.
                if not isinstance(action_input, dict):
                    observation = {
                        "error": "action_input must be a JSON object."
                    }

                    save_step(
                        db,
                        run_id,
                        iteration,
                        "tool_call",
                        tool_name=tool_name,
                        action_input=action_input,
                        action_output=observation,
                        status="error",
                        error_message="action_input must be a JSON object",
                    )

                    messages.append(
                        {
                            "role": "assistant",
                            "content": content,
                        }
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Tool observation: "
                                + json.dumps(observation)
                            ),
                        }
                    )

                    db.commit()
                    continue

                # Validate all required tool arguments before execution.
                required_arguments = (
                    TOOL_DESCRIPTIONS
                    .get(tool_name, {})
                    .get("parameters", {})
                    .get("required", [])
                )

                missing_arguments = [
                    argument
                    for argument in required_arguments
                    if argument not in action_input
                ]

                if missing_arguments:
                    observation = {
                        "error": "Required tool arguments are missing.",
                        "missing_arguments": missing_arguments,
                        "required_arguments": required_arguments,
                        "received_action_input": action_input,
                        "instruction": (
                            "Retry the tool call with all required arguments. "
                            "For search_documents, provide the user's question "
                            "in the query field."
                        ),
                    }

                    save_step(
                        db,
                        run_id,
                        iteration,
                        "tool_call",
                        tool_name=tool_name,
                        action_input=action_input,
                        action_output=observation,
                        status="error",
                        error_message=str(missing_arguments),
                    )

                    messages.append(
                        {
                            "role": "assistant",
                            "content": content,
                        }
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Tool observation: "
                                + json.dumps(observation)
                            ),
                        }
                    )

                    db.commit()
                    continue

                # --------------------------------------------------
                # HUMAN-IN-THE-LOOP APPROVAL
                # --------------------------------------------------

                if tool_name in APPROVAL_REQUIRED:
                    action_id = str(uuid.uuid4())

                    approval = AgentApproval(
                        action_id=action_id,
                        run_id=run_id,
                        action_type=tool_name,
                        action_payload=json.dumps(action_input),
                        status="pending",
                        requested_by=user_id,
                    )

                    db.add(approval)

                    save_step(
                        db,
                        run_id,
                        iteration,
                        "approval_request",
                        tool_name=tool_name,
                        action_input=action_input,
                        action_output={
                            "action_id": action_id,
                            "status": "pending",
                        },
                        status="pending",
                    )

                    run_record.status = "pending_approval"
                    run_record.updated_at = datetime.now(timezone.utc)


                    write_audit(
                        db,
                        run_id,
                        "approval_requested",
                        {
                            "action_id": action_id,
                            "tool_name": tool_name,
                        },
                    )

                    db.commit()

                    return {
                        "run_id": run_id,
                        "status": "pending_approval",
                        "action_id": action_id,
                        "message": (
                            "Human approval is required before "
                            "this action can proceed."
                        ),
                        "iterations": iteration,
                        "total_tokens": total_tokens,
                    }

                # --------------------------------------------------
                # NORMAL TOOL EXECUTION
                # --------------------------------------------------

                try:
                    tool_result = execute_tool(
                        tool_name,
                        action_input,
                    )

                    observation = {
                        "tool": tool_name,
                        "result": tool_result,
                    }
                    tool_evidence.append(
                        json.dumps(observation, default=str)
                     )

                    save_step(
                        db,
                        run_id,
                        iteration,
                        "tool_call",
                        tool_name=tool_name,
                        action_input=action_input,
                        action_output=observation,
                        status="success",
                    )
                    write_audit(
                        db,
                        run_id,
                        "tool_executed",
                        {"tool_name": tool_name},
                    )

                except Exception as exc:
                    observation = {
                        "tool": tool_name,
                        "error": str(exc),
                    }

                    save_step(
                        db,
                        run_id,
                        iteration,
                        "tool_call",
                        tool_name=tool_name,
                        action_input=action_input,
                        action_output=observation,
                        status="error",
                        error_message=str(exc),
                    )

                    write_audit(
                        db,
                        run_id,
                        "tool_error",
                        {
                            "tool_name": tool_name,
                            "error": str(exc),
                        },
                    )

                db.commit()
                messages.append(
                    {
                        "role": "assistant",
                        "content": content,
                    }
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Tool observation:\n"
                            + json.dumps(observation, default=str)
                            + "\nUse this result to decide the next step."
                        ),
                    }
                )

                continue

            # --------------------------------------------------
            # INVALID RESPONSE TYPE
            # --------------------------------------------------

            observation = {
                "error": (
                    "Invalid response type. Return either "
                    "'tool_call' or 'final' in valid JSON."
                )
            }

            save_step(
                db,
                run_id,
                iteration,
                "model_response",
                action_output=observation,
                status="error",
                error_message="Invalid response type",
            )

            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                }
            )
            messages.append(
                {
                    "role": "user",
                    "content": observation["error"],
                }
            )

            db.commit()

        # --------------------------------------------------
        # ITERATION LIMIT
        # --------------------------------------------------
        final_message = (
            "The agent reached its maximum iteration limit "
            "before completing the request."
        )

        run_record.status = "iteration_limit"
        run_record.final_output = final_message
        run_record.updated_at = datetime.now(timezone.utc)

        write_audit(
            db,
            run_id,
            "iteration_limit_reached",
            {"max_iterations": MAX_ITERATIONS},
        )

        db.commit()

        return {
            "run_id": run_id,
            "status": "iteration_limit",
            "answer": final_message,
            "iterations": MAX_ITERATIONS,
            "total_tokens": total_tokens,
        }

    # --------------------------------------------------
    # CENTRALIZED FAILURE HANDLING
    # --------------------------------------------------

    except Exception as exc:
        db.rollback()

        try:
            run_record = (
                db.query(AgentRun)
                .filter(AgentRun.run_id == run_id)
                .first()
            )

            if run_record:
                run_record.status = "failed"
                run_record.final_output = str(exc)
                run_record.updated_at = datetime.now(timezone.utc)

                write_audit(
                    db,
                    run_id,
                    "run_failed",
                    {"error": str(exc)},
                    actor="system",
                )
                db.commit()

        except Exception:
            db.rollback()

        raise

    finally:
        db.close()
