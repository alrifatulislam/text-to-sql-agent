import os
import json
import sqlite3
import faiss
import numpy as np
from contextlib import contextmanager
import threading
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from langchain_community.llms import Ollama
from sklearn.metrics.pairwise import cosine_similarity


# COMPONENT 1: Database Schema Loader

class DatabaseSchemaLoader:
    """Loads and analyzes database schema"""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.schema = None
        self.tables = []

    def load_schema(self) -> Dict[str, Any]:
        """Load full schema"""
        #Set up the connection
        connection = sqlite3.connect(self.db_path)
        cursor = connection.cursor()

        #Get all the table names
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        self.tables = [t[0] for t in cursor.fetchall()]

        schema_info = {}
        for table in self.tables:
            """Let's fetch all the table's info"""
            cursor.execute(f'PRAGMA table_info("{table}");')
            cols = cursor.fetchall()
            columns = []
            for c in cols:
                column_info = {
                    "name": c[1],
                    "type": c[2],
                    "notnull": c[3],
                    "pk": c[5]
                }
                columns.append(column_info)
 
            #Let's get all the foreign key relationships
            cursor.execute(f'PRAGMA foreign_key_list("{table}");')
            fkeys = cursor.fetchall()
            foreign_keys = []
            for f in fkeys:
                fk_info = {
                    "from": f[3],
                    "to_table": f[2],
                    "to": f[4]
                }
                foreign_keys.append(fk_info)

            #Let's put all that extracted information in this dict
            schema_info[table] = {"columns": columns, "foreign_keys": foreign_keys}

        connection.close()
        self.schema = schema_info
        return schema_info

    def get_table_info(self, table_name: str) -> Dict[str, Any]:
        #Return column and foreign key info for one table
        return self.schema.get(table_name, {})

    def get_schema_string(self) -> str:
        """
        Returns a strict, unambiguous schema string for LLM consumption.
        Each table lists columns in parentheses. Table and column names
        with spaces are double-quoted.
        """
        schema_lines = []
        for table_name, table_info in self.schema.items():
            # quote table names with spaces
            tname = f'"{table_name}"' if ' ' in table_name else table_name
            col_lines = []
            for col in table_info['columns']:
                cname = f'"{col["name"]}"' if ' ' in col['name'] else col['name']
                col_lines.append(f"{cname} ({col['type']})")
            schema_lines.append(f"TABLE {tname}: " + ", ".join(col_lines))
        return "\n".join(schema_lines)



# COMPONENT 2: Evidence Retriever

class EvidenceRetriever:
    """Retrieves relevant evidence and context for queries using RAG"""

    def __init__(self, db_id: str, evidence_store_path: str):
        self.db_id = db_id
        self.evidence_store_path = evidence_store_path
        self.embeddings_model = None
        self.evidence_data = []
        self.evidence_embeddings = None
        self.faiss_index = None

    def load_evidence(self) -> List[Dict[str, str]]:
        # Loads JSON evidence file
        evidence_file = f"{self.evidence_store_path}/{self.db_id}.json"
        with open(evidence_file, "r") as f:
            self.evidence_data = json.load(f)
        return self.evidence_data

    def build_vector_store(self):

        self.embeddings_model = SentenceTransformer('all-MiniLM-L6-v2')
        # Combine question + evidence into one text 
        texts = [f"Q: {evd['question']} | E: {evd['evidence']}" for evd in self.evidence_data]
        # Generate embeddings
        self.evidence_embeddings = self.embeddings_model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
        
        # Build FAISS index
        dim = self.evidence_embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(np.array(self.evidence_embeddings, dtype=np.float32))

    def retrieve_evidence(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        if self.faiss_index is None:
            raise RuntimeError("FAISS index not built yet.")
        # Perform similarity search
        q_emb = self.embeddings_model.encode([query], normalize_embeddings=True)
        distances, indices = self.faiss_index.search(np.array(q_emb, dtype=np.float32), k)
        results = []
        # Collect top-k results
        for i, idx in enumerate(indices[0]):
            if idx < len(self.evidence_data):
                item = self.evidence_data[idx]
                results.append({
                    "question": item["question"],
                    "evidence": item["evidence"],
                    "sql": item["sql"],
                    "score": float(distances[0][i])
                })
        # --- Direct visualization ---
        print("Retrieved Evidence:")
        for r in results:
            print(f"Score: {r['score']:.4f} | Q: {r['question']} | E: {r['evidence']}")
        return results


# COMPONENT 3: RAG-Enhanced SQL Generator

class SQLGenerator:
    """Generate SQL using question, schema, and evidence"""

    def __init__(self, model_name: str, temperature: float = 0.1):
        self.model_name = model_name
        self.temperature = temperature
        self.llm = Ollama(model=model_name, temperature=temperature)

    def _construct_prompt(self, question: str, schema: str,
                      evidence: List[Dict[str, Any]]) -> str:

        # join evidence and questions together
        evidence_block = "\n".join([f"Q: {e['question']}\nE: {e['evidence']}" for e in evidence])

        prompt = f"""
                    You are a SQL generation assistant. Produce a single valid SQLite SQL SELECT query only (no explanation).
                    You have access to the database schema and some retrieved evidence. Use them to write the most accurate SQL. 
                    Generate **only one valid SQLite SELECT query**, using **exactly** the tables and columns shown below. Do NOT invent or guess any table or column names.


                    DATABASE SCHEMA:
                    {schema}

                    RETRIEVED EVIDENCE:
                    {evidence_block}

                    QUESTION:
                    {question}

                    RULES:
                    - Return only the SQL query; do not wrap it in backticks or quotes.
                    - Do not include any commentary or "Final Answer" text.
                    - Only SELECT queries are allowed. No INSERT/UPDATE/DELETE/DROP.
                    - If aggregation is requested, include GROUP BY appropriately.
                    - Use table and column names exactly as in schema.
                    - You must use only the columns and tables explicitly shown in the schema.
                    - Quote table names with spaces exactly as in the schema.
                    - Do not invent or assume columns or tables that are not shown.
                    - Do not use unnecessary filters in the SQL. Stick to the question.
                    - Always quote table names that contain spaces using double quotes ("). Example: SELECT * FROM "Air Carriers" WHERE Code = 1;

                    SQL:
                    """
        return prompt.strip()

    def generate_sql(self, question: str, schema: str, evidence: List[Dict[str, Any]]) -> str:
        prompt = self._construct_prompt(question, schema, evidence)
        #print("\n--- DEBUG: Schema being sent to LLM ---")
        #print(schema)
        #print("\n--- DEBUG: Full Prompt ---")
        #print(prompt)
        sql_response = self.llm.invoke(prompt)
        # Basic cleaning: extract content between last newline and semicolon, but mainly strip
        sql = sql_response.strip()
        for prefix in ["SQL:", "Query:", "SELECT", "--"]:
            # don't aggressively strip SELECT
            if sql.startswith(prefix) and prefix != "SELECT":
                sql = sql[len(prefix):].strip()
        # Ensure it starts with SELECT
        if not sql.lower().lstrip().startswith("select"):
            # try to find first SELECT inside response
            idx = sql.lower().find("select")
            if idx != -1:
                sql = sql[idx:]
        # final strip
        sql = sql.strip().rstrip(";")
        return sql + ";"



# COMPONENT 4: Query Executor

class QueryExecutor:
    """Execute SQL queries safely on BIRD databases"""

    def __init__(self, db_path: str, timeout: int = 30):
        self.db_path = db_path
        self.timeout = timeout

    @contextmanager
    def _timeout(self, seconds):
        timer = threading.Timer(seconds, lambda: (_ for _ in ()).throw(TimeoutError("Query timed out")))
        timer.start()
        try:
            yield
        finally:
            timer.cancel()

    def _validate_sql(self, sql: str) -> tuple[bool, str]:
        """Validate SQL for safety"""
        sql_lower = sql.lower()
        disallowed = ["drop ", "delete ", "update ", "insert ", "alter ", "create "]
        for cmd in disallowed:
            if cmd in sql_lower:
                return False, f"Disallowed SQL operation detected: {cmd}"

        # Check for multiple statements
        if sql.count(";") > 1:
            return False, "Multiple SQL statements detected; only one statement is allowed."

        return True, ""

    def execute_query(self, sql: str) -> Dict[str, Any]:
        """Execute SQL query safely"""
        is_valid, error_msg = self._validate_sql(sql)
        if not is_valid:
            return {"success": False, "data": None, "error": error_msg, "row_count": 0}

        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                # Execute with timeout
                with self._timeout(self.timeout):
                    cursor.execute(sql)
                    rows = cursor.fetchall()
                    columns = [description[0] for description in cursor.description]
                    # Convert to list of dicts
                    data = [dict(zip(columns, row)) for row in rows]
                    return {"success": True, "data": data, "error": None, "row_count": len(data)}
        except TimeoutError as te:
            return {"success": False, "data": None, "error": str(te), "row_count": 0}
        except sqlite3.Error as e:
            return {"success": False, "data": None, "error": str(e), "row_count": 0}



# COMPONENT 5: Evidence-Based Insights Generator

class InsightsGenerator:
    """Generate natural language insights using SQL results and evidence"""

    def __init__(self, model_name: str, temperature: float = 0.7):
        self.model_name = model_name
        self.temperature = temperature
        self.llm = Ollama(model=model_name, temperature=temperature)

    def _format_results(self, results: Dict[str, Any]) -> str:
        if not results.get("success"):
            return f"Query failed: {results.get('error', 'Unknown error')}"
        if results["row_count"] == 0:
            return "No results found."
        rows = results["data"]
        formatted = "\n".join([str(r) for r in rows[:5]])
        return f"Top {min(5, len(rows))} rows:\n{formatted}"

    def generate_insights(self, question: str, sql: str,
                          results: Dict[str, Any],
                          evidence: List[Dict[str, Any]]) -> str:
        evidence_summary = "\n".join([e["evidence"] for e in evidence])
        formatted_results = self._format_results(results)
        prompt = f"""
                    You are an analytics assistant. Given the user's question, the executed SQL, the query results, and supporting evidence,
                    write a concise, accurate, evidence-supported natural language answer.

                    Question:
                    {question}

                    Executed SQL:
                    {sql}

                    Query results (first rows shown):
                    {formatted_results}

                    Supporting evidence (top items):
                    {evidence_summary}

                    Instructions:
                    - Start with a one-sentence summary answer.
                    - Then provide 2-4 bullet points explaining key findings and any caveats.
                    - If no rows returned, say so and suggest plausible reasons.
                    - Keep it factual and cite evidence lines above when relevant.

                    Output:
                    """
        response = self.llm.invoke(prompt)
        return response.strip()


### Stretch Goal 1: Evidence Quality Evaluation (7.5 points)

class EvidenceQualityEvaluator:
    """Evaluate the quality of retrieved evidence for SQL generation"""

    def __init__(self):
        # Load a small embedding model for semantic similarity
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def evaluate_relevance(self, query: str, evidence: Dict) -> float:
        """
        Score evidence 0-1 based on relevance to query.
        Uses keyword overlap + semantic similarity.
        """
        # Keyword overlap (simple token intersection)
        query_tokens = set(query.lower().split())
        evidence_tokens = set(evidence.get('question', '').lower().split())
        keyword_score = len(query_tokens & evidence_tokens) / max(1, len(query_tokens))

        # Semantic similarity
        q_emb = self.model.encode([query], normalize_embeddings=True)
        e_emb = self.model.encode([evidence.get('question', '')], normalize_embeddings=True)
        sem_score = float(cosine_similarity(q_emb, e_emb)[0][0])  # 0-1 after normalization

        # Combine (weighted)
        relevance_score = 0.4 * keyword_score + 0.6 * sem_score
        return round(relevance_score, 2)

    def evaluate_utility(self, evidence: Dict, sql_success: bool) -> float:
        """
        Score evidence 0-1 based on whether it helped produce successful SQL.
        If SQL was successful and evidence was used, higher score.
        """
        base_score = 1.0 if sql_success else 0.0
        # Optionally, you can weight by evidence rank or retrieval confidence
        rank_weight = evidence.get('score', 1.0)  # lower distance => higher score
        utility_score = base_score * rank_weight
        return round(min(1.0, utility_score), 2)




# COMPONENT 6: Main RAG-Powered Agent


class CustomSQLAgent:
    """Main RAG-powered Text-to-SQL agent"""

    def __init__(self, db_path: str, db_id: str,
                 evidence_path: str, model: str = "llama3"):
        print("Initializing Custom SQL Agent with RAG...")

        self.schema_loader = DatabaseSchemaLoader(db_path)
        self.evidence_retriever = EvidenceRetriever(db_id, evidence_path)
        self.sql_generator = SQLGenerator(model)
        self.query_executor = QueryExecutor(db_path)
        self.insights_generator = InsightsGenerator(model)

        print("Loading database schema...")
        self.schema_loader.load_schema()

        print("Loading evidence...")
        self.evidence_retriever.load_evidence()

        print("Building vector store...")
        self.evidence_retriever.build_vector_store()

        print("Agent initialization complete!")

    def process_query(self, question: str) -> Dict[str, Any]:
        print(f"\nProcessing query: {question}")
        
        # Retrieve evidence
        evidence = self.evidence_retriever.retrieve_evidence(question)
        
        # Initialize EvidenceQualityEvaluator
        evaluator = EvidenceQualityEvaluator()
        
        # Compute relevance score for each piece of evidence
        for ev in evidence:
            ev['relevance'] = evaluator.evaluate_relevance(question, ev)
            # Utility will be updated after SQL execution
            ev['utility'] = 0.0
        
        # Generate schema string
        schema_str = self.schema_loader.get_schema_string()
        
        # Generate SQL
        sql = self.sql_generator.generate_sql(question, schema_str, evidence)
        
        # Execute SQL and track success
        try:
            results = self.query_executor.execute_query(sql)
            sql_success = results.get("success", False)
        except Exception as e:
            results = {"success": False, "error": str(e)}
            sql_success = False
        
        # Update utility score for each evidence
        for ev in evidence:
            ev['utility'] = evaluator.evaluate_utility(ev, sql_success)
        
        # Generate insights
        insights = self.insights_generator.generate_insights(question, sql, results, evidence)

        print(results)
        
        # Return all data including evidence scores
        return {
            "question": question,
            "evidence": evidence,
            "sql": sql,
            "results": results,
            "insights": insights,
            "success": sql_success
        }

