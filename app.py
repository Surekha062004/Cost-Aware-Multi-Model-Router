
import streamlit as st
import pandas as pd
import plotly.express as px
import requests

from router import process_task
from database import (
    initialize_database,
    save_request,
    get_history
)

from config import (
    N8N_WEBHOOK_URL,
    SMALL_MODEL,
    LARGE_MODEL,
    MODEL_PRICING
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Cost-Aware AI Router",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

initialize_database()


# ==========================================
# PRICING STATUS
# ==========================================

def is_pricing_configured():
    for tier in ["small", "large"]:
        pricing = MODEL_PRICING.get(tier, {})
        if (
            pricing.get("input", 0) <= 0
            or pricing.get("output", 0) <= 0
        ):
            return False
    return True


PRICING_CONFIGURED = is_pricing_configured()


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
}

[data-testid="stHeader"] {
    background-color: #0b1120;
}

[data-testid="stSidebar"] {
    background-color: #111c30;
}

[data-testid="stMetric"] {
    background-color: #172238;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #293750;
}

[data-testid="stMetricLabel"] {
    color: #a8b7cc;
}

[data-testid="stMetricValue"] {
    color: #ffffff;
}

div.stButton > button {
    border-radius: 9px;
    height: 45px;
    font-weight: bold;
    border: 1px solid #375b91;
}

div.stButton > button:hover {
    border-color: #60a5fa;
    color: #60a5fa;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def get_history_data():
    df = get_history()

    if df.empty:
        return df

    df["created_at"] = pd.to_datetime(
        df["created_at"],
        errors="coerce"
    )

    return df


def format_cost(value):
    if not PRICING_CONFIGURED:
        return "Not configured"

    return f"${value:.6f}"


def send_to_n8n(result, user_input):

    if not N8N_WEBHOOK_URL:
        return "Webhook not configured"

    payload = {
        **result,
        "user_input": user_input
    }

    try:
        response = requests.post(
            N8N_WEBHOOK_URL,
            json=payload,
            timeout=10
        )

        response.raise_for_status()

        return "Success"

    except requests.RequestException as error:
        return f"Failed: {error}"


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown(
    """
    <h1 style="color:#60a5fa;">⚡ AI ROUTER</h1>
    <p style="color:#94a3b8;">
    Intelligent Multi-Model Routing System
    </p>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "AI Playground",
        "Cost Analytics",
        "Request History",
        "Architecture"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Configured Models")

st.sidebar.success(
    f"PRIMARY: {SMALL_MODEL}"
)

st.sidebar.info(
    f"ESCALATION: {LARGE_MODEL}"
)

st.sidebar.divider()

st.sidebar.caption("Project: Cost-Aware Multi-Model Router")
st.sidebar.caption("Provider: Groq API")

if PRICING_CONFIGURED:
    st.sidebar.success("Pricing configured")
else:
    st.sidebar.warning("Pricing needs configuration")


# ==========================================
# OVERVIEW DASHBOARD
# ==========================================

if page == "Overview":

    st.title("⚡ Cost-Aware AI Router")

    st.caption(
        "Route every request to the cheapest model "
        "that can actually handle it."
    )

    df = get_history_data()

    total_requests = len(df)

    total_escalations = (
        int(df["escalated"].sum())
        if total_requests else 0
    )

    escalation_rate = (
        total_escalations / total_requests * 100
        if total_requests else 0
    )

    small_model_requests = (
        int(
            df["model_used"].eq(SMALL_MODEL).sum()
        )
        if total_requests else 0
    )

    large_model_requests = (
        int(
            df["model_used"].eq(LARGE_MODEL).sum()
        )
        if total_requests else 0
    )

    total_cost = (
        df["actual_cost"].sum()
        if total_requests else 0
    )

    total_savings = (
        df["savings"].sum()
        if total_requests else 0
    )

    # TOP METRICS

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Requests",
        total_requests
    )

    c2.metric(
        "Escalated Requests",
        total_escalations
    )

    c3.metric(
        "Escalation Rate",
        f"{escalation_rate:.1f}%"
    )

    c4.metric(
        "Small Model Requests",
        small_model_requests
    )

    st.divider()

    c5, c6, c7 = st.columns(3)

    c5.metric(
        "Large Model Requests",
        large_model_requests
    )

    c6.metric(
        "Total API Cost",
        format_cost(total_cost)
    )

    c7.metric(
        "Estimated Savings",
        format_cost(total_savings)
    )

    if not PRICING_CONFIGURED:
        st.warning(
            "API pricing is currently using placeholder values. "
            "Cost and savings figures are not yet meaningful. "
            "Configure verified Groq pricing in config.py."
        )

    st.divider()

    left, right = st.columns(2)

    # MODEL USAGE CHART

    with left:

        st.subheader("Model Usage Distribution")

        if total_requests:

            model_counts = (
                df["model_used"]
                .value_counts()
                .reset_index()
            )

            model_counts.columns = [
                "Model",
                "Requests"
            ]

            fig = px.pie(
                model_counts,
                names="Model",
                values="Requests",
                hole=0.55,
                template="plotly_dark"
            )

            fig.update_layout(
                paper_bgcolor="#0b1120",
                plot_bgcolor="#0b1120"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info(
                "No model usage data available. "
                "Submit a request in AI Playground."
            )

    # ESCALATION CHART

    with right:

        st.subheader("Routing Distribution")

        if total_requests:

            routing_data = pd.DataFrame({
                "Routing Type": [
                    "Normal Requests",
                    "Escalated Requests"
                ],
                "Requests": [
                    total_requests - total_escalations,
                    total_escalations
                ]
            })

            fig = px.bar(
                routing_data,
                x="Routing Type",
                y="Requests",
                color="Routing Type",
                template="plotly_dark"
            )

            fig.update_layout(
                paper_bgcolor="#0b1120",
                plot_bgcolor="#0b1120",
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info("No routing data available.")

    st.divider()

    st.subheader("Recent Requests")

    if total_requests:

        st.dataframe(
            df[
                [
                    "id",
                    "task_type",
                    "model_used",
                    "confidence",
                    "escalated",
                    "created_at"
                ]
            ].head(10),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("Your recent requests will appear here.")


# ==========================================
# AI PLAYGROUND
# ==========================================

elif page == "AI Playground":

    st.title("🧠 AI Task Playground")

    st.write(
        "Submit your task. The intelligent router "
        "will choose the appropriate AI model."
    )

    task_type = st.selectbox(
        "Select Task Type",
        [
            "Classification",
            "Extraction",
            "Summarisation",
            "Q&A"
        ]
    )

    task_descriptions = {
        "Classification": "Classify text into suitable categories.",
        "Extraction": "Extract important entities and information.",
        "Summarisation": "Generate a concise summary of text.",
        "Q&A": "Answer questions accurately."
    }

    st.info(task_descriptions[task_type])

    user_input = st.text_area(
        "Enter your input",
        height=220,
        placeholder="Enter your question or text here..."
    )

    if st.button(
        "🚀 Run Intelligent Routing",
        use_container_width=True
    ):

        if not user_input.strip():

            st.warning("Please enter some input.")

        else:

            try:

                with st.spinner(
                    "AI Router is processing your request..."
                ):

                    result = process_task(
                        task_type,
                        user_input
                    )

                    # Save result to SQLite
                    save_request(
                        result,
                        user_input
                    )

                st.success("Request completed successfully!")

                st.subheader("AI Response")

                st.markdown(result["answer"])

                st.divider()

                st.subheader("Routing Information")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Selected Model",
                    result["model_used"]
                )

                c2.metric(
                    "Confidence",
                    f"{result['confidence'] * 100:.1f}%"
                )

                c3.metric(
                    "Escalation",
                    "Yes" if result["escalated"] else "No"
                )

                if result["escalated"]:

                    st.warning(
                        "The request was escalated to the larger model."
                    )

                else:

                    st.success(
                        "The smaller model handled the request."
                    )

                st.write(
                    "**Escalation reason:**",
                    result["escalation_reason"] or "Not required"
                )

                st.write(
                    "**Input tokens:**",
                    result["input_tokens"]
                )

                st.write(
                    "**Output tokens:**",
                    result["output_tokens"]
                )

                st.write(
                    "**Actual API cost:**",
                    format_cost(result["actual_cost"])
                )

                st.write(
                    "**Estimated savings:**",
                    format_cost(result["savings"])
                )

                if not PRICING_CONFIGURED:
                    st.caption(
                        "Cost figures are placeholders until "
                        "verified model pricing is configured."
                    )

                st.divider()

                # N8N AUTOMATION

                st.subheader("Automation Status")

                webhook_status = send_to_n8n(
                    result,
                    user_input
                )

                if webhook_status == "Success":

                    st.success(
                        "n8n webhook triggered successfully."
                    )

                elif webhook_status == "Webhook not configured":

                    st.info(
                        "n8n webhook is not configured yet. "
                        "You can connect it later."
                    )

                else:

                    st.warning(
                        f"n8n webhook issue: {webhook_status}"
                    )

            except Exception as error:

                st.error(
                    f"Request failed: {error}"
                )


# ==========================================
# COST ANALYTICS
# ==========================================

elif page == "Cost Analytics":

    st.title("📊 Cost Analytics")

    df = get_history_data()

    if df.empty:

        st.info("No requests available for analysis.")

    else:

        if not PRICING_CONFIGURED:

            st.warning(
                "Pricing is not configured. The current cost "
                "values are placeholders and should not be "
                "used to claim actual savings."
            )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Actual Cost",
            format_cost(df["actual_cost"].sum())
        )

        c2.metric(
            "Estimated Baseline Cost",
            format_cost(df["baseline_cost"].sum())
        )

        c3.metric(
            "Estimated Savings",
            format_cost(df["savings"].sum())
        )

        st.divider()

        st.subheader("Actual Cost vs Estimated Baseline")

        if PRICING_CONFIGURED:

            fig = px.bar(
                df.sort_values("id"),
                x="id",
                y=["actual_cost", "baseline_cost"],
                barmode="group",
                template="plotly_dark",
                labels={
                    "id": "Request ID",
                    "value": "Cost (USD)",
                    "variable": "Cost Type"
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Cumulative Estimated Savings")

            cumulative = df.sort_values("id").copy()

            cumulative["cumulative_savings"] = (
                cumulative["savings"].cumsum()
            )

            fig = px.line(
                cumulative,
                x="id",
                y="cumulative_savings",
                markers=True,
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info(
                "Cost charts will become meaningful after "
                "you configure verified Groq model pricing."
            )

        st.divider()

        st.subheader("Token Usage")

        token_df = df[
            ["id", "input_tokens", "output_tokens"]
        ].copy()

        fig = px.bar(
            token_df,
            x="id",
            y=["input_tokens", "output_tokens"],
            barmode="group",
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ==========================================
# REQUEST HISTORY
# ==========================================

elif page == "Request History":

    st.title("📜 Request History")

    df = get_history_data()

    if df.empty:

        st.info("No request history available.")

    else:

        st.write(
            f"Total stored requests: **{len(df)}**"
        )

        search_text = st.text_input(
            "Search requests",
            placeholder="Search task, input, model or answer..."
        )

        filtered_df = df.copy()

        if search_text:

            search_mask = (
                filtered_df["user_input"]
                .fillna("")
                .str.contains(
                    search_text,
                    case=False,
                    regex=False
                )
                |
                filtered_df["answer"]
                .fillna("")
                .str.contains(
                    search_text,
                    case=False,
                    regex=False
                )
                |
                filtered_df["model_used"]
                .fillna("")
                .str.contains(
                    search_text,
                    case=False,
                    regex=False
                )
            )

            filtered_df = filtered_df[search_mask]

        task_filter = st.selectbox(
            "Filter by Task Type",
            [
                "All",
                "Classification",
                "Extraction",
                "Summarisation",
                "Q&A"
            ]
        )

        if task_filter != "All":

            filtered_df = filtered_df[
                filtered_df["task_type"] == task_filter
            ]

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

        csv = filtered_df.to_csv(index=False)

        st.download_button(
            "⬇ Download CSV",
            data=csv,
            file_name="router_history.csv",
            mime="text/csv"
        )

        if not filtered_df.empty:

            selected_id = st.selectbox(
                "View request details",
                filtered_df["id"].tolist()
            )

            selected_request = filtered_df[
                filtered_df["id"] == selected_id
            ].iloc[0]

            with st.expander("Request Details"):

                st.write(
                    "**Task:**",
                    selected_request["task_type"]
                )

                st.write(
                    "**User Input:**",
                    selected_request["user_input"]
                )

                st.write(
                    "**Answer:**",
                    selected_request["answer"]
                )

                st.write(
                    "**Model:**",
                    selected_request["model_used"]
                )

                st.write(
                    "**Escalation Reason:**",
                    selected_request["escalation_reason"]
                )


# ==========================================
# SYSTEM ARCHITECTURE
# ==========================================

elif page == "Architecture":

    st.title("🏗️ System Architecture")

    st.write(
        "The system uses intelligent routing to select "
        "between two Groq-hosted language models."
    )

    st.subheader("Routing Pipeline")

    architecture_steps = [
        ("1. User Request", "User submits a question or text."),
        ("2. Streamlit UI", "Collects the task type and input."),
        ("3. Complexity Detection", "Checks request complexity."),
        ("4. Small Model", "Processes the first attempt."),
        ("5. Confidence Evaluation", "Checks returned confidence and output format."),
        ("6. Escalation", "Complex or low-confidence requests go to the larger model."),
        ("7. Cost Calculation", "Calculates estimated token-based API costs."),
        ("8. SQLite Database", "Stores requests and routing information."),
        ("9. n8n Automation", "Receives webhook data for automated workflows.")
    ]

    for title, description in architecture_steps:

        with st.container(border=True):

            st.markdown(f"**{title}**")

            st.caption(description)

    st.divider()

    st.subheader("Model Responsibilities")

    c1, c2 = st.columns(2)

    with c1:

        st.success("PRIMARY MODEL")

        st.markdown(f"### {SMALL_MODEL}")

        st.write(
            "- Simple questions\n"
            "- Basic classification\n"
            "- Text extraction\n"
            "- Short summaries\n"
            "- Straightforward tasks"
        )

    with c2:

        st.info("ESCALATION MODEL")

        st.markdown(f"### {LARGE_MODEL}")

        st.write(
            "- Complex reasoning\n"
            "- Detailed analysis\n"
            "- Multi-step tasks\n"
            "- Difficult questions\n"
            "- Low-confidence requests"
        )

    st.divider()

    st.subheader("Technology Stack")

    technologies = pd.DataFrame({
        "Component": [
            "Frontend",
            "AI Provider",
            "Models",
            "Backend Logic",
            "Database",
            "Automation",
            "Analytics"
        ],
        "Technology": [
            "Streamlit",
            "Groq API",
            "GPT-OSS models",
            "Python",
            "SQLite",
            "n8n",
            "Pandas and Plotly"
        ]
    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("n8n Integration")

    st.write(
        "The application sends request results to an n8n "
        "webhook when N8N_WEBHOOK_URL is configured."
    )

    if N8N_WEBHOOK_URL:

        st.success("n8n webhook URL is configured.")

    else:

        st.warning(
            "n8n webhook is not configured. "
            "We will connect the automation workflow in a later step."
        )

    st.divider()

    st.caption(
        "Cost-Aware Multi-Model Router | Capstone Project"
    )
