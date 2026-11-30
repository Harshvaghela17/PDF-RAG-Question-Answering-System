import os

from dotenv import load_dotenv

print("\n[CONFIG] Loading environment variables...")

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL is missing")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing")

print("[CONFIG] Environment variables loaded successfully")