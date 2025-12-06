import os
import json
import streamlit as st
from custom_sql_agent import CustomSQLAgent

# ==============================
# Configuration
# ==============================
TRAIN_DB_DIR = "data/bird/train/train_databases"
EVIDENCE_DIR = "data/evidence_store"
LLM_MODEL = "llama3"

# ==============================
# Discover all databases
# ==============================
db_options = {}
for db_folder in os.listdir(TRAIN_DB_DIR):
    db_folder_path = os.path.join(TRAIN_DB_DIR, db_folder)
    if os.path.isdir(db_folder_path):
        sqlite_files = [f for f in os.listdir(db_folder_path) if f.endswith(".sqlite")]
        if sqlite_files:
            db_file = sqlite_files[0]
            db_path = os.path.join(db_folder_path, db_file)
            db_options[db_folder] = db_path

if not db_options:
    st.error(f"No SQLite databases found in {TRAIN_DB_DIR}")
    st.stop()

# ==============================
# Sidebar - database selection
# ==============================
st.sidebar.title("Database Selection")
selected_db_name = st.sidebar.selectbox("Choose a database", list(db_options.keys()))
db_path = db_options[selected_db_name]
db_id = selected_db_name

# ==============================
# Initialize agent
# ==============================
st.sidebar.text("Initializing agent...")
try:
    agent = CustomSQLAgent(
        db_path=db_path,
        db_id=db_id,
        evidence_path=EVIDENCE_DIR,
        model=LLM_MODEL
    )
    st.sidebar.success("Agent ready!")
except Exception as e:
    st.sidebar.error(f"Error initializing agent: {e}")
    st.stop()

# ==============================
# Auto-generate sample questions from evidence
# ==============================
evidence_file_path = os.path.join(EVIDENCE_DIR, f"{db_id}.json")
sample_questions = []
if os.path.exists(evidence_file_path):
    with open(evidence_file_path, "r") as f:
        evidence_data = json.load(f)
    # Take first 3 unique questions as samples
    questions_seen = set()
    for item in evidence_data:
        q = item.get("question")
        if q and q not in questions_seen:
            sample_questions.append(q)
            questions_seen.add(q)
        if len(sample_questions) >= 3:
            break

# ==============================
# Main query input
# ==============================
st.title("RAG-Powered Text-to-SQL Agent")
st.write("Choose a sample question or enter a custom query:")

# Sample queries dropdown
selected_sample_query = None
if sample_questions:
    selected_sample_query = st.selectbox("Choose a sample question", ["-- Select --"] + sample_questions)
st.write("Or")
# Manual query text area
manual_query = st.text_area("Enter a custom query", height=120)

# Determine which query to run
query_to_run = None
if selected_sample_query and selected_sample_query != "-- Select --":
    query_to_run = selected_sample_query
elif manual_query.strip():
    query_to_run = manual_query.strip()

if st.button("Run Query"):
    if query_to_run:
        with st.spinner("Processing query..."):
            try:
                result = agent.process_query(query_to_run)
                
                st.subheader("Generated SQL")
                st.code(result.get("sql", "No SQL generated"), language="sql")
                
                st.subheader("Insights / Answer")
                st.write(result.get("insights", "No insights generated"))
                
                st.subheader("Retrieved Evidence")
                evidence_list = result.get("evidence", [])
                if evidence_list:
                    for i, ev in enumerate(evidence_list, start=1):
                        st.markdown(f"**Evidence {i}:** {ev['question']} → {ev['sql']}")
                else:
                    st.write("No evidence retrieved.")
            except Exception as e:
                st.error(f"Error processing query: {e}")
    else:
        st.warning("Please select or enter a query.")
