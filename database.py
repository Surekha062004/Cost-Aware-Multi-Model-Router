
import sqlite3
import pandas as pd

DB_NAME = "router_history.db"


def get_connection():
    return sqlite3.connect(DB_NAME)


def initialize_database():

    conn = get_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_type TEXT,
            user_input TEXT,
            answer TEXT,
            model_used TEXT,
            confidence REAL,
            escalated INTEGER,
            escalation_reason TEXT,
            input_tokens INTEGER,
            output_tokens INTEGER,
            actual_cost REAL,
            baseline_cost REAL,
            savings REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()


def save_request(data, user_input):

    conn = get_connection()

    conn.execute("""
        INSERT INTO requests (
            task_type, user_input, answer,
            model_used, confidence, escalated,
            escalation_reason, input_tokens,
            output_tokens, actual_cost,
            baseline_cost, savings
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data["task_type"],
        user_input,
        data["answer"],
        data["model_used"],
        data["confidence"],
        int(data["escalated"]),
        data["escalation_reason"],
        data["input_tokens"],
        data["output_tokens"],
        data["actual_cost"],
        data["baseline_cost"],
        data["savings"]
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

    return df
