import os
from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# --- GLOBAL VARIABLES ---
# We define the variable here, but we DON'T load the heavy data yet.
db = None
# --- SETUP: ROBUST PATH FINDING ---
# This finds the exact folder where agent.py lives, no matter where you run the command from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FAISS_PATH = os.path.join(BASE_DIR, "faiss_index")

# --- HELPER: Lazy Loader ---
def get_database():
    global db
    if db is None:
        print(f"--- 🧠 Looking for Brain at: {DB_FAISS_PATH} ---")
        try:
            embeddings = HuggingFaceEmbeddings(
                model_name='sentence-transformers/all-MiniLM-L6-v2',
                model_kwargs={'device': 'cpu'}
            )
            db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
            print("✅ Brain Loaded! Ready to answer.")
        except Exception as e:
            print(f"⚠️ CRITICAL ERROR: Could not load database at {DB_FAISS_PATH}")
            print(f"Error details: {e}")
            return None
    return db

# --- TOOL 1: Datasheet Search ---
def search_technical_manuals(query: str) -> str:
    """
    Searches the uploaded PDF manuals for specific technical details.
    Use this whenever the user asks about chip specs, pinouts, voltage limits, or datasheet info.
    Args:
        query: The specific question to look up (e.g., "What is the max input voltage?").
    """
    # Load the DB now (Just-In-Time)
    database = get_database()
    
    if database is None:
        return "Error: Database could not be loaded. Please run 'python ingest.py' first."
        
    # 1. Search the database for the 3 most relevant paragraphs
    results = database.similarity_search(query, k=3)
    
    # 2. Combine the findings into one block of text
    context_text = "\n\n".join([doc.page_content for doc in results])
    
    return f"Fact Check from Manuals:\n{context_text}"

# --- TOOL 2: LED Resistor Calculator ---
def calculate_led_resistor(supply_voltage: float, led_forward_voltage: float, current_ma: float) -> str:
    """
    Calculates the precise resistor needed for an LED circuit.
    """
    if supply_voltage <= led_forward_voltage:
        return "Error: Supply voltage must be higher than the LED voltage."
    
    voltage_drop = supply_voltage - led_forward_voltage
    current_amps = current_ma / 1000
    resistance = voltage_drop / current_amps
    power_watts = voltage_drop * current_amps
    
    return f"Resistor Needed: {resistance:.2f} Ohms. Power: {power_watts:.3f} Watts."

# --- TOOL 3: IoT Battery Life Estimator ---
def estimate_iot_battery(battery_mah: float, active_current_ma: float, sleep_current_ua: float, duty_cycle_percent: float) -> str:
    """
    Estimates battery life for an IoT device based on usage.
    """
    sleep_ma = sleep_current_ua / 1000
    active_time = duty_cycle_percent / 100
    sleep_time = 1 - active_time
    average_current = (active_current_ma * active_time) + (sleep_ma * sleep_time)
    
    hours = battery_mah / average_current
    days = hours / 24
    
    return f"Estimated Life: {days:.1f} days ({hours:.0f} hours)."

# --- AGENT CONFIGURATION ---
root_agent = LlmAgent(
    name="engineering_assistant_pro",
    model="gemini-flash-latest", 
    description="An expert hardware engineer with access to technical manuals and calculation tools.",
    instruction="""
    You are a Senior Embedded Engineer.
    
    RULES:
    1. If the user asks about a component's specs (like "max voltage", "pinout", "current draw"), 
       IMMEDIATELY use the 'search_technical_manuals' tool. Do not guess.
    2. If the user asks about LED resistors, use 'calculate_led_resistor'.
    3. If the user asks about battery life, use 'estimate_iot_battery'.
    
    Always answer professionally and cite the manual if you used the search tool.
    """,
    tools=[search_technical_manuals, calculate_led_resistor, estimate_iot_battery]
)

