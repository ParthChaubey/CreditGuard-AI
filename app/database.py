
import sqlite3
import json
from pathlib import Path

# Store the database in the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "creditguard.db"


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                default_probability REAL NOT NULL,
                decision_threshold REAL NOT NULL,
                classification TEXT NOT NULL,
                applicant_inputs TEXT NOT NULL,
                shap_contributions TEXT
            )
        """)
        connection.commit()


def save_prediction(prediction):
    with get_connection() as connection:
        connection.execute("""
            INSERT INTO predictions (
                timestamp,
                default_probability,
                decision_threshold,
                classification,
                applicant_inputs,
                shap_contributions
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            prediction["timestamp"],
            prediction["probability"],
            prediction["threshold"],
            prediction["classification"],
            json.dumps(prediction["inputs"]),
            json.dumps(prediction.get("shap_contributions", []))
        ))
        connection.commit()


def get_recent_predictions(limit=100):
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT id, timestamp, default_probability,
                   decision_threshold, classification
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


def get_prediction_details(prediction_id):
    with get_connection() as connection:
        row = connection.execute("""
            SELECT *
            FROM predictions
            WHERE id = ?
        """, (prediction_id,)).fetchone()

    if row is None:
        return None

    result = dict(row)
    result["applicant_inputs"] = json.loads(result["applicant_inputs"])
    result["shap_contributions"] = json.loads(
        result["shap_contributions"] or "[]"
    )
    return result


def get_database_summary():
    with get_connection() as connection:
        total = connection.execute("""
            SELECT COUNT(*) FROM predictions
        """).fetchone()[0]

        high_risk = connection.execute("""
            SELECT COUNT(*) FROM predictions
            WHERE classification = 'Higher risk'
        """).fetchone()[0]

        average_probability = connection.execute("""
            SELECT AVG(default_probability) FROM predictions
        """).fetchone()[0]

    return {
        "total_predictions": total,
        "higher_risk_predictions": high_risk,
        "average_probability": average_probability or 0
    }
