"""
StoryForge — SQLite Project & Settings Persistence
Stores Production Bibles, scene items, rendered assets, QA audit reports, and settings.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import settings

DB_PATH = settings.storage_path / "storyforge.db"


def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    settings.ensure_dirs()
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS projects (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        premise TEXT,
        status TEXT NOT NULL,
        mode TEXT DEFAULT 'cinematic_stills',
        bible_json TEXT,
        scenes_json TEXT,
        qa_report_json TEXT,
        output_video_path TEXT,
        thumbnail_path TEXT,
        duration REAL DEFAULT 0.0,
        error_message TEXT,
        created_at REAL,
        updated_at REAL
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS settings (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """)

    conn.commit()
    conn.close()


def save_project(project: Dict[str, Any]) -> Dict[str, Any]:
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()

    now = time.time()
    bible_json = json.dumps(project.get("production_bible")) if project.get("production_bible") else None
    scenes_json = json.dumps(project.get("scenes")) if project.get("scenes") else None
    qa_report_json = json.dumps(project.get("qa_report")) if project.get("qa_report") else None

    cursor.execute("""
    INSERT INTO projects (
        id, title, premise, status, mode, bible_json, scenes_json,
        qa_report_json, output_video_path, thumbnail_path, duration,
        error_message, created_at, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET
        title=excluded.title,
        premise=excluded.premise,
        status=excluded.status,
        mode=excluded.mode,
        bible_json=excluded.bible_json,
        scenes_json=excluded.scenes_json,
        qa_report_json=excluded.qa_report_json,
        output_video_path=excluded.output_video_path,
        thumbnail_path=excluded.thumbnail_path,
        duration=excluded.duration,
        error_message=excluded.error_message,
        updated_at=excluded.updated_at
    """, (
        project["id"],
        project.get("title", "Untitled Short"),
        project.get("premise", ""),
        project.get("status", "draft"),
        project.get("mode", "cinematic_stills"),
        bible_json,
        scenes_json,
        qa_report_json,
        project.get("output_video_path"),
        project.get("thumbnail_path"),
        float(project.get("duration", 0.0)),
        project.get("error_message"),
        project.get("created_at", now),
        now,
    ))

    conn.commit()
    conn.close()
    return project


def get_project(project_id: str) -> Optional[Dict[str, Any]]:
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        return None

    data = dict(row)
    if data.get("bible_json"):
        try:
            data["production_bible"] = json.loads(data["bible_json"])
        except Exception:
            data["production_bible"] = None

    if data.get("scenes_json"):
        try:
            data["scenes"] = json.loads(data["scenes_json"])
        except Exception:
            data["scenes"] = []

    if data.get("qa_report_json"):
        try:
            data["qa_report"] = json.loads(data["qa_report_json"])
        except Exception:
            data["qa_report"] = None

    return data


def list_projects() -> List[Dict[str, Any]]:
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM projects ORDER BY updated_at DESC")
    rows = cursor.fetchall()
    conn.close()

    result = []
    for r in rows:
        d = dict(r)
        if d.get("bible_json"):
            try:
                d["production_bible"] = json.loads(d["bible_json"])
            except Exception:
                pass
        if d.get("scenes_json"):
            try:
                d["scenes"] = json.loads(d["scenes_json"])
            except Exception:
                pass
        if d.get("qa_report_json"):
            try:
                d["qa_report"] = json.loads(d["qa_report_json"])
            except Exception:
                pass
        result.append(d)
    return result


def delete_project(project_id: str) -> bool:
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM projects WHERE id = ?", (project_id,))
    deleted = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return deleted


def set_setting(key: str, value: str):
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))
    conn.commit()
    conn.close()


def get_setting(key: str, default: str = "") -> str:
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT value FROM settings WHERE key = ?", (key,))
    row = cursor.fetchone()
    conn.close()
    return row["value"] if row else default


# Initialize on import
init_db()
