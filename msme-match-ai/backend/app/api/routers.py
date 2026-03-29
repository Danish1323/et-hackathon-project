import os
from fastapi import APIRouter, UploadFile, File, HTTPException

from dotenv import load_dotenv
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
env_path = os.path.join(root_dir, 'msme-match-ai', '.env')
# Given router is in backend/app/api/routers.py -> root_dir is et-hackathon
# Actually, wait. msme-match-ai is inside et-hackathon.
# Let's fix path carefully.
import pathlib
backend_dir = pathlib.Path(__file__).parent.parent.parent
env_path = backend_dir.parent / '.env'
load_dotenv(env_path)

try:
    from openai import OpenAI
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY"),
    )
except Exception:
    client = None

from app.models.schemas import AnalyzeResponse
from app.services.extractor import extract_text, extract_profile_from_text
from app.services.matcher import perform_matching

router = APIRouter()

@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_file(file: UploadFile = File(...)):
    if client is None or not os.environ.get("OPENROUTER_API_KEY"):
        raise HTTPException(status_code=500, detail="OpenRouter API key not configured or client failed to initialize.")
        
    temp_path = f"temp_{file.filename}"
    try:
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
            
        text = extract_text(temp_path, file.filename)
    except Exception as e:
        if os.path.exists(temp_path): os.remove(temp_path)
        raise HTTPException(status_code=400, detail=str(e))
        
    if os.path.exists(temp_path):
        os.remove(temp_path)
        
    try:
        profile = extract_profile_from_text(text, client)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM extraction failed: {str(e)}")
        
    try:
        matches = perform_matching(profile, client)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Matching/Ensemble failed: {str(e)}")
        
    return AnalyzeResponse(profile=profile, matches=matches)
