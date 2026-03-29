from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routers import router
from app.db.database import init_db

app = FastAPI(title="MSME Match AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    init_db()
    # Pre-train models
    from app.services.matcher import train_models
    train_models()

app.include_router(router, prefix="/api")
