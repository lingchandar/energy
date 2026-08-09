"""
QuantAlpha AI — Environment Verification & Database Initialisation Script
========================================================================
This script connects to your local PostgreSQL 16 database and local Redis
instance, pings them to verify connectivity, and automatically creates
all 20+ database tables if they do not exist.

Run it in your virtual environment:
    python verify_setup.py
"""

import sys
from pathlib import Path

# Add the current directory to path so python can find the 'app' module
sys.path.append(str(Path(__file__).resolve().parent))

import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect
import redis

# Load env variables from .env file
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
REDIS_URL = os.getenv("REDIS_URL")

print("==================================================")
print("   QuantAlpha AI Setup & Connection Verifier")
print("==================================================")

# 1. Verify PostgreSQL & Create Tables
print("\n[1/2] Connecting to PostgreSQL database...")
if not DATABASE_URL:
    print("❌ ERROR: DATABASE_URL is not set in your .env file!")
    sys.exit(1)

try:
    # Connect
    engine = create_engine(DATABASE_URL)
    with engine.connect() as conn:
        print("✅ Successfully connected to PostgreSQL!")
        
    # Import models to register them with metadata
    from app.models import Base
    
    # Create all tables if they don't exist
    print("🔨 Initialising database schema (creating tables)...")
    Base.metadata.create_all(engine)
    
    # Inspect tables to confirm
    inspector = inspect(engine)
    tables = inspector.get_table_names()
    print(f"✅ Success! Created/verified {len(tables)} tables in database 'quantalpha'.")
    print(f"   Tables: {', '.join(tables)}")

except Exception as e:
    print("❌ ERROR: Failed to connect or create tables in PostgreSQL!")
    print(f"   Details: {e}")
    sys.exit(1)

# 2. Verify Redis Connection
print("\n[2/2] Connecting to Redis...")
if not REDIS_URL:
    print("❌ ERROR: REDIS_URL is not set in your .env file!")
    sys.exit(1)

try:
    r = redis.from_url(REDIS_URL)
    if r.ping():
         print("✅ Successfully connected to Redis!")
    else:
         print("❌ ERROR: Redis ping failed!")
except Exception as e:
    print("❌ ERROR: Failed to connect to Redis!")
    print(f"   Details: {e}")
    print("   Make sure Docker is running and you started the Redis container:")
    print("   docker run --name qa-redis -p 6379:6379 -d redis")
    sys.exit(1)

print("\n==================================================")
print("🎉 SETUP VERIFIED SUCCESSFULLY! Everything is ready.")
print("==================================================")
