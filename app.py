
# ============================================================
# COST-AWARE MULTI-MODEL ROUTER
# Streamlit + Groq + SQLite + n8n
# File: app.py
# ============================================================

import os
import sqlite3
import requests
from datetime import datetime

import pandas as pd
import streamlit as st
from groq import Groq
from dotenv import load_dotenv


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

st.set_page_config(
    page_title="Cost-Aware Multi-Model Router",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

SMALL_MODEL = os.getenv(
    "SMALL_MODEL",
    "openai/gpt-oss-20b"
)

LARGE_MODEL = os.getenv(
    "LARGE_MODEL",
    "openai/gpt-oss-120b"
)

CONFIDENCE_THRESHOLD = float(
    os.getenv("CONFIDENCE_THRESHOLD", "0.75")
)

N8N_WEBHOOK_URL = os.getenv(
    "N8N_WEBHOOK_URL", ""
)

DB_PATH = "router_history.db"

# Standard synchronous Groq API prices.
# USD per 1 million tokens.
# Update these values if Groq changes its pricing.

MODEL_PRICING = {
    "openai/gpt-oss-20b": {
        "input": 0.075,
        "output": 0.30
    },

    "openai/gpt-oss-120b": {
        "input": 0.15,
        "output": 0.60
    }
}

if not GROQ_API_KEY:
    st.error(
        "GROQ_API_KEY is missing. "
        "Please configure your .env file."
    )
    st.stop()

client = Groq(api_key=GROQ_API_KEY)


# ============================================================
# 2. DATABASE CONNECTION
# ============================================================

def get_connection():

    return sqlite3.connect(DB_PATH)


# ============================================================
# 3. DATABASE INITIALIZATION AND MIGRATION
# ============================================================

def initialize_database():

    conn = get_connection()
    cursor = conn.cursor()

    # Create table if it does not exist.
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS requests (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            timestamp TEXT,

            question TEXT,

            answer TEXT,

            task_type TEXT,

            selected_model TEXT,

            confidence REAL,

            escalated INTEGER DEFAULT 0,

            input_tokens INTEGER DEFAULT 0,

            output_tokens INTEGER DEFAULT 0,

            actual_cost REAL DEFAULT 0,

            baseline_cost REAL DEFAULT 0,

            estimated_savings REAL DEFAULT 0,

            escalation_reason TEXT
        )
    """)

    # Get all existing columns.
    cursor.execute("PRAGMA table_info(requests)")

    existing_columns = {
        column[1] for column in cursor.fetchall()
    }

    # Required columns and their SQL types.
    required_columns = {

        "timestamp": "TEXT",

        "question": "TEXT",

        "answer": "TEXT",

        "task_type": "TEXT",

        "selected_model": "TEXT",

        "confidence": "REAL",

        "escalated": "INTEGER DEFAULT 0",

        "input_tokens": "INTEGER DEFAULT 0",

        "output_tokens": "INTEGER DEFAULT 0",

        "actual_cost": "REAL DEFAULT 0",

        "baseline_cost": "REAL DEFAULT 0",

        "estimated_savings": "REAL DEFAULT 0",

        "escalation_reason": "TEXT"
    }

    # Automatically add missing columns.
    for column_name, column_type in required_columns.items():

        if column_name not in existing_columns:

            cursor.execute(
                f"ALTER TABLE requests "
                f"ADD COLUMN {column_name} {column_type}"
            )

    conn.commit()
    conn.close()


def save_request(data):

    conn = get_connection()

    conn.execute("""
        INSERT INTO requests (

            timestamp,
            question,
            answer,
            task_type,
            selected_model,
            confidence,
            escalated,
            input_tokens,
            output_tokens,
            actual_cost,
            baseline_cost,
            estimated_savings,
            escalation_reason

        )

        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (

        data["timestamp"],

        data["question"],

        data["answer"],

        data["task_type"],

        data["selected_model"],

        data["confidence"],

        int(data["escalated"]),

        data["input_tokens"],

        data["output_tokens"],

        data["actual_cost"],

        data["baseline_cost"],

        data["estimated_savings"],

        data["escalation_reason"]

    ))

    conn.commit()
    conn.close()


def get_history():

    conn = get_connection()

    df = pd.read_sql_query(
        "SELECT * FROM requests ORDER BY id DESC",
        conn
    )

    conn.close()

    # Defensive protection for older database schemas.
    # Migration normally ensures these columns exist.
    numeric_columns = [
        "confidence",
        "escalated",
        "input_tokens",
        "output_tokens",
        "actual_cost",
        "baseline_cost",
        "estimated_savings"
    ]

    for column in numeric_columns:

        if column not in df.columns:
            df[column] = 0

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        ).fillna(0)

    return df


# Run database migration before accessing history.
initialize_database()


# ============================================================
# 4. COST CALCULATOR
# ============================================================

def calculate_api_cost(
    model,
    input_tokens,
    output_tokens
):

    if model not in MODEL_PRICING:

        raise ValueError(
            f"Pricing not configured for {model}"
        )

    pricing = MODEL_PRICING[model]

    input_cost = (
        input_tokens / 1_000_000
    ) * pricing["input"]

    output_cost = (
        output_tokens / 1_000_000
    ) * pricing["output"]

    total_cost = input_cost + output_cost

    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": total_cost
    }


def calculate_savings(
    actual_cost,
    original_input_tokens,
    final_output_tokens
):

    # Baseline: use the large model once
    # for the original request.

    baseline = calculate_api_cost(
        LARGE_MODEL,
        original_input_tokens,
        final_output_tokens
    )

    baseline_cost = baseline["total_cost"]

    savings = baseline_cost - actual_cost

    if baseline_cost > 0:

        savings_percentage = (
            savings / baseline_cost
        ) * 100

    else:

        savings_percentage = 0

    return {
        "baseline_cost": baseline_cost,
        "actual_cost": actual_cost,
        "savings": savings,
        "savings_percentage": savings_percentage
    }


# ============================================================
# 5. TASK CLASSIFICATION
# ============================================================

def classify_task(question):

    question = question.lower()

    if any(word in question for word in [
        "translate",
        "translation",
        "convert language"
    ]):

        return "Translation"

    elif any(word in question for word in [
        "extract",
        "extraction",
        "identify entities"
    ]):

        return "Extraction"

    elif any(word in question for word in [
        "summarize",
        "summary",
        "shorten"
    ]):

        return "Summarization"

    elif any(word in question for word in [
        "code",
        "debug",
        "program",
        "algorithm",
        "system design"
    ]):

        return "Coding / Complex"

    elif any(word in question for word in [
        "compare",
        "analyze",
        "reason",
        "evaluate",
        "in detail"
    ]):

        return "Complex Q&A"

    else:

        return "General Q&A"


# ============================================================
# 6. CONFIDENCE CHECKER
# ============================================================

def calculate_confidence(question, answer):

    """
    Simple heuristic confidence score.

    This is NOT a verified probability of correctness.
    """

    confidence = 0.95

    question = question.lower()
    answer = answer.lower()

    complex_terms = [

        "architecture",
        "debug",
        "algorithm",
        "compare",
        "analyze",
        "in detail",
        "system design",
        "complex"
    ]

    for term in complex_terms:

        if term in question:

            confidence -= 0.06

    if len(question.split()) > 100:

        confidence -= 0.15

    if len(answer.strip()) < 30:

        confidence -= 0.20

    uncertainty_terms = [

        "i am not sure",
        "i cannot determine",
        "i don't know",
        "insufficient information"
    ]

    if any(
        term in answer
        for term in uncertainty_terms
    ):

        confidence -= 0.25

    return max(
        0.0,
        min(0.99, confidence)
    )


# ============================================================
# 7. GROQ API FUNCTION
# ============================================================

def call_groq_model(question, model):

    response = client.chat.completions.create(

        model=model,

        messages=[

            {
                "role": "system",

                "content": (
                    "You are a helpful AI assistant. "
                    "Give accurate, clear and relevant answers."
                )
            },

            {
                "role": "user",

                "content": question
            }

        ],

        temperature=0.3
    )

    answer = (
        response.choices[0].message.content or ""
    )

    usage = response.usage

    if usage is None:

        raise RuntimeError(
            "Groq did not return token usage."
        )

    return {

        "answer": answer,

        "model": model,

        "input_tokens": usage.prompt_tokens,

        "output_tokens": usage.completion_tokens,

        "total_tokens": usage.total_tokens

    }


# ============================================================
# 8. ROUTING ENGINE
# ============================================================

def process_request(question):

    api_calls = []

    # STEP 1: Call the small model.
    small_result = call_groq_model(
        question,
        SMALL_MODEL
    )

    api_calls.append(small_result)

    # STEP 2: Check confidence.
    confidence = calculate_confidence(
        question,
        small_result["answer"]
    )

    escalated = False

    escalation_reason = "Not required"

    final_result = small_result

    # STEP 3: Escalation condition.
    if (

        confidence < CONFIDENCE_THRESHOLD

        or not small_result["answer"].strip()

    ):

        escalated = True

        if not small_result["answer"].strip():

            escalation_reason = "Empty response"

        else:

            escalation_reason = (
                "Confidence below threshold"
            )

        # STEP 4: Call large model.
        large_result = call_groq_model(
            question,
            LARGE_MODEL
        )

        api_calls.append(large_result)

        final_result = large_result

        confidence = calculate_confidence(
            question,
            large_result["answer"]
        )

    # STEP 5: Calculate cost of ALL API calls.
    actual_cost = 0.0

    for call in api_calls:

        cost = calculate_api_cost(

            call["model"],

            call["input_tokens"],

            call["output_tokens"]

        )

        actual_cost += cost["total_cost"]

    # STEP 6: Token usage.
    # First call input = original request.
    original_input_tokens = (
        small_result["input_tokens"]
    )

    # Final call output = delivered answer.
    final_output_tokens = (
        final_result["output_tokens"]
    )

    total_input_tokens = sum(
        call["input_tokens"]
        for call in api_calls
    )

    total_output_tokens = sum(
        call["output_tokens"]
        for call in api_calls
    )

    # STEP 7: Calculate estimated savings.
    savings_data = calculate_savings(

        actual_cost,

        original_input_tokens,

        final_output_tokens

    )

    # STEP 8: Return final result.
    return {

        "question": question,

        "answer": final_result["answer"],

        "task_type": classify_task(question),

        "selected_model": final_result["model"],

        "confidence": confidence,

        "escalated": escalated,

        "escalation_reason": escalation_reason,

        "input_tokens": total_input_tokens,

        "output_tokens": total_output_tokens,

        "actual_cost": actual_cost,

        "baseline_cost": savings_data["baseline_cost"],

        "estimated_savings": savings_data["savings"],

        "savings_percentage": savings_data[
            "savings_percentage"
        ],

        "api_calls": api_calls,

        "timestamp": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

    }


# ============================================================
# 9. N8N WEBHOOK INTEGRATION
# ============================================================

def send_to_n8n(data):

    if not N8N_WEBHOOK_URL:

        return (
            False,
            "n8n webhook is not configured."
        )

    try:

        response = requests.post(

            N8N_WEBHOOK_URL,

            json={

                "event": "router_request_completed",

                "question": data["question"],

                "answer": data["answer"],

                "model": data["selected_model"],

                "confidence": data["confidence"],

                "escalated": data["escalated"],

                "actual_cost": data["actual_cost"],

                "estimated_savings": data[
                    "estimated_savings"
                ],

                "input_tokens": data["input_tokens"],

                "output_tokens": data["output_tokens"],

                "timestamp": data["timestamp"]

            },

            timeout=10

        )

        response.raise_for_status()

        return (
            True,
            "n8n workflow triggered successfully."
        )

    except requests.RequestException as error:

        return (
            False,
            f"n8n error: {error}"
        )


# ============================================================
# 10. SESSION STATE
# ============================================================

if "latest_result" not in st.session_state:

    st.session_state.latest_result = None

if "n8n_status" not in st.session_state:

    st.session_state.n8n_status = None


# ============================================================
# 11. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.title("⚡ COST ROUTER")

    st.caption(
        "Intelligent Multi-Model Routing"
    )

    page = st.radio(

        "NAVIGATION",

        [

            "Overview",

            "AI Playground",

            "Cost Analytics",

            "Request History",

            "Architecture"

        ]

    )

    st.divider()

    st.subheader("Configured Models")

    st.success(
        f"PRIMARY: {SMALL_MODEL}"
    )

    st.info(
        f"ESCALATION: {LARGE_MODEL}"
    )

    st.divider()

    st.caption(
        f"Confidence threshold: "
        f"{CONFIDENCE_THRESHOLD * 100:.0f}%"
    )

    st.divider()

    st.caption(
        "Project: Cost-Aware Multi-Model Router"
    )


# ============================================================
# 12. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    st.title(
        "Cost-Aware Multi-Model Router"
    )

    st.caption(
        "Route every request to the cheapest model "
        "that can handle it."
    )

    history = get_history()

    total_requests = len(history)

    total_cost = history["actual_cost"].sum()

    total_savings = history[
        "estimated_savings"
    ].sum()

    escalations = int(
        history["escalated"].sum()
    )

    small_requests = (
        total_requests - escalations
    )

    average_cost = (
        total_cost / total_requests
        if total_requests > 0 else 0
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Requests",
        total_requests
    )

    col2.metric(
        "Total API Cost",
        f"${total_cost:.8f}"
    )

    col3.metric(
        "Total Estimated Savings",
        f"${total_savings:.8f}"
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Small Model Requests",
        small_requests
    )

    col5.metric(
        "Escalated Requests",
        escalations
    )

    col6.metric(
        "Average Cost / Request",
        f"${average_cost:.8f}"
    )

    st.divider()

    st.subheader(
        "Configured Models"
    )

    st.write(
        "Primary Model:",
        SMALL_MODEL
    )

    st.write(
        "Escalation Model:",
        LARGE_MODEL
    )

    st.subheader(
        "Recent Requests"
    )

    if not history.empty:

        st.dataframe(
            history.head(10),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No requests available. "
            "Go to AI Playground to start."
        )


# ============================================================
# 13. AI PLAYGROUND PAGE
# ============================================================

elif page == "AI Playground":

    st.title("AI Playground")

    st.caption(
        "Test intelligent model routing."
    )

    question = st.text_area(

        "Enter your prompt",

        height=150,

        placeholder=(
            "Example: Explain RAG architecture "
            "with a practical example."
        )

    )

    if st.button(
        "Run Router",
        type="primary",
        use_container_width=True
    ):

        if not question.strip():

            st.warning(
                "Please enter a question."
            )

        else:

            try:

                with st.spinner(
                    "Processing your request..."
                ):

                    result = process_request(
                        question
                    )

                    # Save to database.
                    save_request(result)

                    # Save current result.
                    st.session_state.latest_result = result

                    # Trigger n8n.
                    st.session_state.n8n_status = (
                        send_to_n8n(result)
                    )

            except Exception as error:

                st.error(
                    f"Request failed: {error}"
                )

    result = st.session_state.latest_result

    if result:

        st.divider()

        st.subheader(
            "Generated Answer"
        )

        st.markdown(
            result["answer"]
        )

        st.divider()

        st.subheader(
            "Routing Information"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Selected Model",
            result["selected_model"]
        )

        col2.metric(
            "Confidence",
            f"{result['confidence'] * 100:.1f}%"
        )

        col3.metric(
            "Escalation",
            "Yes" if result["escalated"] else "No"
        )

        if result["escalated"]:

            st.warning(
                "The request was escalated to "
                "the larger model."
            )

        else:

            st.success(
                "The smaller model handled the request."
            )

        st.write(
            "**Task Type:**",
            result["task_type"]
        )

        st.write(
            "**Escalation Reason:**",
            result["escalation_reason"]
        )

        st.divider()

        st.subheader(
            "Token Usage"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Input Tokens (all calls)",
            result["input_tokens"]
        )

        col2.metric(
            "Output Tokens (all calls)",
            result["output_tokens"]
        )

        st.divider()

        st.subheader(
            "Cost Analysis"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Actual API Cost",
            f"${result['actual_cost']:.8f}"
        )

        col2.metric(
            "Baseline Cost",
            f"${result['baseline_cost']:.8f}"
        )

        col3.metric(
            "Estimated Savings",
            f"${result['estimated_savings']:.8f}",
            f"{result['savings_percentage']:.2f}%"
        )

        st.caption(
            "Baseline assumes one large-model call "
            "using the original request input and final "
            "answer output token counts. Actual cost includes "
            "every API call, including escalation."
        )

        st.divider()

        st.subheader(
            "Individual API Call Breakdown"
        )

        for index, call in enumerate(
            result["api_calls"],
            start=1
        ):

            call_cost = calculate_api_cost(

                call["model"],

                call["input_tokens"],

                call["output_tokens"]

            )

            with st.expander(
                f"API Call {index}: {call['model']}"
            ):

                st.write(
                    "Input Tokens:",
                    call["input_tokens"]
                )

                st.write(
                    "Output Tokens:",
                    call["output_tokens"]
                )

                st.write(
                    "Total Tokens:",
                    call["total_tokens"]
                )

                st.write(
                    f"Actual Call Cost: "
                    f"${call_cost['total_cost']:.8f}"
                )

        if st.session_state.n8n_status:

            ok, message = (
                st.session_state.n8n_status
            )

            if ok:

                st.success(message)

            else:

                st.warning(message)


# ============================================================
# 14. COST ANALYTICS PAGE
# ============================================================

elif page == "Cost Analytics":

    st.title(
        "Cost Analytics"
    )

    history = get_history()

    if history.empty:

        st.info(
            "No cost data available yet."
        )

    else:

        total_cost = history[
            "actual_cost"
        ].sum()

        total_baseline = history[
            "baseline_cost"
        ].sum()

        total_savings = history[
            "estimated_savings"
        ].sum()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Actual Spending",
            f"${total_cost:.8f}"
        )

        col2.metric(
            "Baseline Spending",
            f"${total_baseline:.8f}"
        )

        col3.metric(
            "Total Estimated Savings",
            f"${total_savings:.8f}"
        )

        st.divider()

        st.subheader(
            "Actual Cost vs Baseline Cost"
        )

        chart_data = history[
            ["actual_cost", "baseline_cost"]
        ].iloc[::-1].copy()

        chart_data.index = range(
            1, len(chart_data) + 1
        )

        st.line_chart(chart_data)

        st.subheader(
            "Cost Per Request"
        )

        cost_chart = history[
            ["actual_cost"]
        ].iloc[::-1].copy()

        cost_chart.index = range(
            1, len(cost_chart) + 1
        )

        st.bar_chart(cost_chart)

        st.subheader(
            "Model Usage"
        )

        model_counts = history[
            "selected_model"
        ].value_counts()

        st.bar_chart(model_counts)

        st.subheader(
            "Escalation Statistics"
        )

        st.write(
            "Total Requests:",
            len(history)
        )

        st.write(
            "Total Escalations:",
            int(history["escalated"].sum())
        )

        escalation_rate = (
            history["escalated"].mean() * 100
        )

        st.write(
            f"Escalation Rate: {escalation_rate:.2f}%"
        )


# ============================================================
# 15. REQUEST HISTORY PAGE
# ============================================================

elif page == "Request History":

    st.title(
        "Request History"
    )

    history = get_history()

    if history.empty:

        st.info(
            "No request history available."
        )

    else:

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(

            label="Download Request History CSV",

            data=csv_data,

            file_name="router_history.csv",

            mime="text/csv"

        )


# ============================================================
# 16. ARCHITECTURE PAGE
# ============================================================

elif page == "Architecture":

    st.title(
        "System Architecture"
    )

    st.markdown("""
    ## Cost-Aware Multi-Model Router

    ```text
              USER REQUEST
                   |
                   v
              STREAMLIT UI
                   |
                   v
              TASK CLASSIFIER
                   |
                   v
              SMALL MODEL
              GPT-OSS 20B
                   |
                   v
              CONFIDENCE CHECK
                   |
             +-----+-----+
             |           |
           PASS         FAIL
             |           |
             v           v
          FINAL       LARGE MODEL
          ANSWER      GPT-OSS 120B
             |           |
             |           v
             |       FINAL ANSWER
             |           |
             +-----+-----+
                   |
                   v
              COST CALCULATOR
                   |
                   v
              SQLITE DATABASE
                   |
             +-----+------+
             |            |
             v            v
          DASHBOARD      N8N
          ANALYTICS      EMAIL
    ```

    ### Main Components

    1. Streamlit - User interface.
    2. Groq API - Model inference.
    3. GPT-OSS 20B - Primary model.
    4. GPT-OSS 120B - Escalation model.
    5. Confidence checker - Heuristic routing score.
    6. Cost calculator - Token-based cost tracking.
    7. SQLite - Request history.
    8. n8n - Email and automation workflow.
    """)

    st.divider()

    st.subheader(
        "Model Pricing Configuration"
    )

    pricing_data = []

    for model, pricing in MODEL_PRICING.items():

        pricing_data.append({

            "Model": model,

            "Input Price / 1M Tokens ($)": (
                pricing["input"]
            ),

            "Output Price / 1M Tokens ($)": (
                pricing["output"]
            )

        })

    pricing_df = pd.DataFrame(
        pricing_data
    )

    st.dataframe(
        pricing_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Standard synchronous API pricing. "
        "Verify current prices against your Groq account."
    )


# ============================================================
# END OF APPLICATION
# ============================================================
