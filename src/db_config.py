
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")


def connect_db():
    return psycopg.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=os.getenv("DB_PORT", "5432"),
        dbname=os.getenv("DB_NAME", "ai_insight_360"),
        user=os.getenv("DB_USER", "admin"),
        password=os.environ["DB_PASSWORD"],
        connect_timeout=5,
    )
