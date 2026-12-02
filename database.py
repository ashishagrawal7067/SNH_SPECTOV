"""SQLite storage: decisions, outcomes, source checks and model versions."""
import json
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id INTEGER, decision TEXT, risk REAL, confidence REAL,
    model_version INTEGER, trace TEXT,
    created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS outcomes (
    decision_id INTEGER PRIMARY KEY, defaulted INTEGER, correct INTEGER, cause TEXT);
CREATE TABLE IF NOT EXISTS source_checks (
    source TEXT, field TEXT, checked INTEGER, correct INTEGER,
    PRIMARY KEY (source, field));
CREATE TABLE IF NOT EXISTS model_versions (
    version INTEGER PRIMARY KEY, slope REAL, intercept REAL, outcomes_used INTEGER);
"""


class Database:
    def __init__(self, path):
        # check_same_thread=False lets Streamlit reuse the connection
        self.con = sqlite3.connect(path, check_same_thread=False)
        # Faster saving: do not wait for the disk after every single row
        self.con.execute("PRAGMA synchronous = OFF")
        self.con.executescript(SCHEMA)

    def run(self, sql, values=()):
        with self.con:                       # commits automatically
            return self.con.execute(sql, values)

    def rows(self, sql, values=()):
        cursor = self.con.execute(sql, values)
        names = [column[0] for column in cursor.description]
        return [dict(zip(names, row)) for row in cursor.fetchall()]

    def save_decision(self, trace):
        cursor = self.run(
            "INSERT INTO decisions (application_id, decision, risk, confidence,"
            " model_version, trace) VALUES (?,?,?,?,?,?)",
            (trace["application_id"], trace["decision"], trace["risk"],
             trace["confidence"], trace["model_version"], json.dumps(trace)))
        return cursor.lastrowid

    def reset(self):
        for table in ["decisions", "outcomes", "source_checks", "model_versions"]:
            self.run(f"DELETE FROM {table}")

    def close(self):
        self.con.close()
