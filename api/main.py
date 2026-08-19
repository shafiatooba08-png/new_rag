from fastapi import FastAPI

from api.routers.chat import router as chat_router
from tts.router import router as tts_router
from stt.router import router as stt_router

from email_service.router import router as email_router

from memory.database import create_tables
from fastapi.middleware.cors import CORSMiddleware



# Create database tables
create_tables()


app = FastAPI(
    title="Company RAG Assistant"
)


# -------------------------
# CORS (allows the voice agent HTML page to call this API)
# -------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------------
# Existing Routers
# -------------------------

app.include_router(
    chat_router
)


app.include_router(
    tts_router
)


app.include_router(
    email_router
)


app.include_router(
    stt_router
)

# -------------------------
# Home
# -------------------------

@app.get("/")
def home():

    return {
        "message": "RAG API Running"
    }