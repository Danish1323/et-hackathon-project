import json
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from typing import List
from app.db.database import get_historical_data
from app.models.schemas import BorrowerProfile, MatchResult

with open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "lenders.json"), "r") as f:
    LENDERS = json.load(f)

scaler = StandardScaler()
X_train = []
y_train = []
lender_models = {}

def train_models():
    global scaler, X_train, y_train, lender_models
    rows = get_historical_data()
    if not rows:
        return
    
    X = []
    y = []
    for row in rows:
        X.append([row[0], row[1], row[2]])
        y.append(row[3])
    
    if len(X) == 0:
        return
        
    X_train = np.array(X)
    scaler.fit(X_train)
    X_scaled = scaler.transform(X_train)
    
    for lender in LENDERS:
        name = lender["name"]
        lender_x = [X_scaled[i] for i, label in enumerate(y) if label == name]
        if lender_x:
            nn = NearestNeighbors(n_neighbors=1, algorithm='auto')
            nn.fit(lender_x)
            lender_models[name] = nn
            
def get_ml_score(profile_vector: np.ndarray, lender_name: str) -> float:
    if lender_name not in lender_models:
        return 50.0 
        
    nn = lender_models[lender_name]
    dist, _ = nn.kneighbors(profile_vector)
    # Smoother decay curve: Distance of 0 is 100, decays slower so it doesn't drop straight to 0.
    score = max(0.0, 100.0 - (dist[0][0] * 12.0))
    return min(100.0, score)

def get_rule_score(profile: BorrowerProfile, lender: dict) -> float:
    score = 0
    p_income = profile.monthly_income
    stab_map = {"high": 3, "medium": 2, "low": 1}
    p_stab = stab_map.get(profile.income_stability.lower(), 1)
    r_count = len(profile.risk_flags)
    
    l_stab = stab_map.get(lender["preferred_stability"].lower(), 2)
    
    if p_income >= lender["min_income"]:
        score += 40
    elif p_income >= lender["min_income"] * 0.8:
        score += 20
        
    if p_stab >= l_stab:
        score += 30
    elif p_stab == l_stab - 1:
        score += 15
        
    if lender["risk_tolerance"] == "high":
        score += max(0, 30 - (r_count * 5))
    elif lender["risk_tolerance"] == "medium":
        score += max(0, 30 - (r_count * 10))
    else:
        score += max(0, 30 - (r_count * 15))
    return score

def get_llm_evaluations(profile: BorrowerProfile, lenders: List[dict], client) -> List[dict]:
    prompt = f"""
You are an expert AI loan advisor speaking directly to a small business owner. Evaluate the fit between their Borrower Profile and the following Lenders.
Assign a matching "llm_score" (0 to 100) for each lender.
For the "explanation", write a very clear, highly readable breakdown explaining EXACTLY why they match or fail. 
Make it sound like friendly, actionable advice. Format your explanation strictly with these 3 bullet points using `\\n` for newlines:
- **Strengths:** [Why it works well]
- **Concerns:** [Risks or issues]
- **Verdict:** [Final transparent recommendation]

Borrower Profile:
{profile.model_dump_json(indent=2)}

Lenders:
{json.dumps([{ 'name': l['name'], 'min_income': l['min_income'], 'preferred_stability': l['preferred_stability'], 'risk_tolerance': l['risk_tolerance'] } for l in lenders], indent=2)}

Return ONLY a valid JSON array matching the exact list of lenders in order, strictly using this schema:
[
  {{ "llm_score": 85, "explanation": "- **Strengths:** [text]\\n- **Concerns:** [text]\\n- **Verdict:** [text]" }}
]
No markdown wrapping, just the raw JSON array. Keep formatting exact and use \\n properly so it renders cleanly.
"""
    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[{"role": "user", "content": prompt}]
        )
        t = response.choices[0].message.content.replace("```json", "").replace("```", "").strip()
        evals = json.loads(t)
        if isinstance(evals, list) and len(evals) == len(lenders):
            return evals
        else:
            print(f"[LLM WARN] Expected {len(lenders)} evaluations, got {len(evals) if isinstance(evals, list) else 'non-list'}")
    except Exception as e:
        print(f"[LLM ERROR] Ensemble evaluation failed: {e}")
    
    return [{"llm_score": 50, "explanation": "AI evaluation failed to generate."} for _ in lenders]

def perform_matching(profile: BorrowerProfile, client) -> List[MatchResult]:
    if not lender_models:
        train_models()
        
    stab_map = {"high": 3, "medium": 2, "low": 1}
    p_stab_val = stab_map.get(profile.income_stability.lower(), 1)
    
    try:
        profile_vec = scaler.transform([[profile.monthly_income, p_stab_val, len(profile.risk_flags)]])
    except:
        profile_vec = np.zeros((1, 3))

    llm_evals = get_llm_evaluations(profile, LENDERS, client)

    matches = []
    for i, lender in enumerate(LENDERS):
        rule_score = get_rule_score(profile, lender)
        ml_score = get_ml_score(profile_vec, lender["name"])
        
        llm_score = llm_evals[i].get("llm_score", 50)
        explanation = llm_evals[i].get("explanation", "Good fit.")
        
        final_score = (rule_score * 0.4) + (ml_score * 0.3) + (llm_score * 0.3)
        
        matches.append(MatchResult(
            name=lender["name"],
            interest_rate=lender["interest_rate"],
            rule_score=round(rule_score, 1),
            ml_score=round(ml_score, 1),
            llm_score=round(float(llm_score), 1),
            match_score=round(final_score, 1),
            explanation=explanation
        ))
        
    matches.sort(key=lambda x: x.match_score, reverse=True)
    return matches
