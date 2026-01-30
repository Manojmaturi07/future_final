import asyncio
import json
import aiomysql
from dataclasses import dataclass
from pydantic_ai import Agent, RunContext
# UPDATED IMPORTS
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider
from models import CareerRoadmap

# --- CONFIGURATION ---
GOOGLE_API_KEY = "Google_API_Key"  # <--- PASTE KEY HERE

DB_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password": "Rupesh@26",
    "db": "futuremap"
}

# --- MODEL SETUP (FIXED) ---
# 1. Create the Provider with the API Key
provider = GoogleProvider(api_key=GOOGLE_API_KEY)

# 2. Create the Model using the Provider
# Use 'gemini-1.5-flash' or 'gemini-2.0-flash-exp'
model = GoogleModel(
    'gemini-2.5-flash',
    provider=provider
)


@dataclass
class FutureMapDeps:
    db_conn: aiomysql.Connection
    user_email: str


# --- AGENT DEFINITION ---
future_map_agent = Agent(
    model,
    deps_type=FutureMapDeps,
    output_type=CareerRoadmap,
    system_prompt=(
        "You are the FutureMap Career Advisor. Analyze the profile and "
        "generate a roadmap. If the tool returns 'User not found', "
        "do NOT generate a roadmap."
    )
)


# --- SELF-HEALING DATABASE SETUP ---
async def setup_database():
    print("Checking database status...")
    conn = await aiomysql.connect(
        host=DB_CONFIG["host"],
        user=DB_CONFIG["user"],
        password=DB_CONFIG["password"]
    )
    async with conn.cursor() as cur:
        # 1. Ensure DB exists
        await cur.execute(f"CREATE DATABASE IF NOT EXISTS {DB_CONFIG['db']}")
        await cur.execute(f"USE {DB_CONFIG['db']}")

        # 2. Check if tables exist and have auto_increment
        # We try to create them. If they exist, we ensure ID is auto_increment

        await cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                email VARCHAR(255) UNIQUE NOT NULL,
                name VARCHAR(100),
                password VARCHAR(255),
                phone_number VARCHAR(20)
            )
        """)

        await cur.execute("""
            CREATE TABLE IF NOT EXISTS profile (
                id INT AUTO_INCREMENT PRIMARY KEY,
                email VARCHAR(255) NOT NULL,
                age INT,
                complete TINYINT(1) DEFAULT 0,
                gender VARCHAR(20),
                goal VARCHAR(255),
                interest JSON,
                stream VARCHAR(50),
                FOREIGN KEY (email) REFERENCES users(email) ON DELETE CASCADE
            )
        """)

        # 3. FIX: If table existed but lacked AUTO_INCREMENT (Common in migrations)
        try:
            await cur.execute("ALTER TABLE profile MODIFY COLUMN id INT AUTO_INCREMENT")
            await cur.execute("ALTER TABLE users MODIFY COLUMN id INT AUTO_INCREMENT")
        except Exception:
            pass  # Ignore if already correct

        # 4. Insert Sample Data
        await cur.execute("SELECT COUNT(*) FROM users")
        (count,) = await cur.fetchone()

        if count == 0:
            print("Inserting sample data...")
            # Note: We do NOT pass 'id' here, relying on Auto Increment
            await cur.execute("""
                INSERT INTO users (email, name, password, phone_number)
                VALUES ('student@example.com', 'Anjali', 'pass123', '9876543210')
            """)

            # Fetch the new ID or just rely on email link
            await cur.execute("""
                INSERT INTO profile (email, age, complete, gender, goal, interest, stream)
                VALUES ('student@example.com', 21, 1, 'Female', 'AI Researcher', 
                        '["Machine Learning", "Math"]', 'Computer Science')
            """)
            await conn.commit()
            print("Sample data inserted!")

    conn.close()
    print("Database ready.\n")
# --- TOOL ---
@future_map_agent.system_prompt
async def get_student_context(ctx: RunContext[FutureMapDeps]) -> str:
    async with ctx.deps.db_conn.cursor(aiomysql.DictCursor) as cur:
        query = """
            SELECT u.name, u.phone_number, p.* FROM users u 
            JOIN profile p ON u.email = p.email 
            WHERE u.email = %s
        """
        await cur.execute(query, (ctx.deps.user_email,))
        data = await cur.fetchone()

    if not data:
        return "User not found"

    try:
        interests = json.loads(data['interest']) if isinstance(data['interest'], str) else data['interest']
        interests_str = ", ".join(interests) if isinstance(interests, list) else str(interests)
    except:
        interests_str = str(data['interest'])

    return (
        f"USER PROFILE:\n"
        f"- Name: {data['name']}\n"
        f"- Stream: {data['stream']}\n"
        f"- Interests: {interests_str}\n"
        f"- Goal: {data['goal']}"
    )


# --- MAIN RUNNER ---
async def run_future_map(email: str):
    await setup_database()

    conn = await aiomysql.connect(**DB_CONFIG)
    deps = FutureMapDeps(db_conn=conn, user_email=email)

    try:
        print(f"--- Analyzing Profile for: {email} ---")
        result = await future_map_agent.run(
            "Generate my career roadmap.",
            deps=deps
        )

        roadmap = result.output

        if roadmap.suggested_career == "User not found":
            print("Error: User not found.")
            return

        print(f"\nRecommended Career: {roadmap.suggested_career}")
        print(f"Overview: {roadmap.current_standing}")
        print("\n--- Roadmap ---")
        for i, step in enumerate(roadmap.milestones, 1):
            print(f"{i}. {step}")

    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        conn.close()


if __name__ == "__main__":
    mail=input("Enter your email: ")
    asyncio.run(run_future_map(mail))