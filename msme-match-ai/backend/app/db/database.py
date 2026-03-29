import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "msme_historical.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS historical_loans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            monthly_income REAL,
            income_stability_score INTEGER,
            risk_flags_count INTEGER,
            lender_name TEXT,
            approved INTEGER
        )
    ''')
    
    # Check if empty
    cursor.execute('SELECT COUNT(*) FROM historical_loans')
    if cursor.fetchone()[0] == 0:
        import random
        random.seed(42)  # For deterministic recreation
        data = []
        lenders_config = {
            "Bajaj Finance": {"min_inc": 20000, "max_inc": 80000, "stab": [2, 3], "risk": [0, 1, 2]},
            "Shriram Finance": {"min_inc": 15000, "max_inc": 60000, "stab": [1, 2], "risk": [1, 2, 3, 4]},
            "HDFC Bank": {"min_inc": 50000, "max_inc": 200000, "stab": [3], "risk": [0]},
            "Lendingkart": {"min_inc": 10000, "max_inc": 40000, "stab": [1, 2], "risk": [2, 3, 4, 5]},
            "Tata Capital": {"min_inc": 30000, "max_inc": 100000, "stab": [2, 3], "risk": [0, 1, 2]},
            "Kotak Mahindra Bank": {"min_inc": 45000, "max_inc": 200000, "stab": [3], "risk": [0]},
            "FlexiLoans": {"min_inc": 12000, "max_inc": 45000, "stab": [1, 2], "risk": [2, 3, 4]},
            "Piramal Capital": {"min_inc": 25000, "max_inc": 80000, "stab": [2], "risk": [1, 2, 3]},
            "IDFC First Bank": {"min_inc": 40000, "max_inc": 150000, "stab": [3], "risk": [0, 1]},
            "U GRO Capital": {"min_inc": 20000, "max_inc": 75000, "stab": [2, 3], "risk": [1, 2, 3]}
        }
        
        # Generate 1000 realistic past successful loans
        for _ in range(1000):
            lender_name = random.choice(list(lenders_config.keys()))
            cfg = lenders_config[lender_name]
            
            # 80% chance to tightly fit strict lender rules (since they are approved), 20% exceptions (edge cases)
            if random.random() < 0.8:
                inc = random.randint(cfg["min_inc"], cfg["max_inc"])
                stab = random.choice(cfg["stab"])
                risk = random.choice(cfg["risk"])
            else:
                inc = random.randint(cfg["min_inc"] - 5000, cfg["max_inc"] + 20000)
                stab = random.choice([1, 2, 3])
                risk = random.randint(0, 5)
                
            inc = max(5000, inc) # Minimum floor income bounding
            data.append((inc, stab, risk, lender_name, 1))
            
        cursor.executemany('''
            INSERT INTO historical_loans 
            (monthly_income, income_stability_score, risk_flags_count, lender_name, approved) 
            VALUES (?, ?, ?, ?, ?)
        ''', data)
        conn.commit()
    conn.close()

def get_historical_data():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('SELECT monthly_income, income_stability_score, risk_flags_count, lender_name FROM historical_loans WHERE approved=1')
    rows = cursor.fetchall()
    conn.close()
    return rows
