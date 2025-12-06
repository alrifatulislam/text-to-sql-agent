"""
Test script for Custom SQL Agent
"""
from custom_sql_agent import CustomSQLAgent

def main():
    # Example: Using airline database
    db_path = "data/bird/train/train_databases/airline/airline.sqlite"
    db_id =  "airline"
    evidence_path = "data/evidence_store"
    
    # Initialize agent
    agent = CustomSQLAgent(
        db_path=db_path,
        db_id=db_id,
        evidence_path=evidence_path,
        model="llama3"
    )
    
    # Test questions
    questions = [
        "How many total flights are recorded in the dataset?",
        "What are the top 10 most common origin airports?",
        "How many flights were cancelled?"
        #"Among the flights operated by American Airlines Inc., how many of them were scheduled to land in New York?"
    ]
    
    # Process each question
    for question in questions:
        result = agent.process_query(question)
        
        print("\n" + "="*80)
        print("FINAL RESULTS")
        print("="*80)
        print(f"\nQuestion: {result['question']}")
        print(f"\nSQL: {result['sql']}")
        print(f"\nInsights:\n{result['insights']}")
        for ev in result['evidence']:
            print(f"- Q: {ev['question']}")
            print(f"  E: {ev['evidence']}")
            print(f"  Original Score: {ev.get('score', 'N/A')}")
            print(f"  Relevance: {ev.get('relevance', 'N/A')}")
            print(f"  Utility: {ev.get('utility', 'N/A')}")
            print()
        print("\n" + "="*80 + "\n")

if __name__ == "__main__":
    main()