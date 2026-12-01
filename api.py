import os
import shutil
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

from src.document_processor import process_document
from src.gemini_extractor import extract_metadata, induce_conventions
from src.prediction import load_few_shot_examples

TEMP_DIR = "temp_uploads"
os.makedirs(TEMP_DIR, exist_ok=True)
ALLOWED_EXTENSIONS = {".docx", ".png", ".jpg", ".jpeg"}

# Filled once at startup so every request uses exactly the same examples
# and the same learned conventions as the batch prediction pipeline.
STATE = {"examples": [], "conventions": ""}


@asynccontextmanager
async def lifespan(app: FastAPI):
    examples = load_few_shot_examples()  # same loader as prediction.py (docx + png, full text)
    STATE["examples"] = examples
    STATE["conventions"] = induce_conventions(examples) if examples else ""
    print(f"✅ Loaded {len(examples)} training examples for in-context learning.")
    yield


app = FastAPI(title="Agreement Metadata Extraction API", lifespan=lifespan)


@app.post("/extract")
def extract_document_metadata(file: UploadFile = File(...)):
    # Plain `def` on purpose: FastAPI runs it in a threadpool, so the blocking
    # Gemini call does not freeze the event loop.
    filename = file.filename or ""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported format: '{ext}'")

    temp_filepath = os.path.join(TEMP_DIR, f"{uuid.uuid4()}{ext}")

    try:
        with open(temp_filepath, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        text = process_document(temp_filepath)  # routes docx -> parser, images -> OCR
        if not text or not text.strip():
            raise HTTPException(status_code=422, detail="Could not extract text from the document.")

        metadata = extract_metadata(
            text,
            few_shot_examples=STATE["examples"],
            conventions=STATE["conventions"],
        )
        if not metadata:
            raise HTTPException(status_code=502, detail="The language model returned no metadata.")

        return JSONResponse(content={
            "status": "success",
            "filename": filename,
            "metadata": {
                "agreement_value": metadata.get("agreement_value"),
                "agreement_start_date": metadata.get("agreement_start_date"),
                "agreement_end_date": metadata.get("agreement_end_date"),
                "renewal_notice_days": metadata.get("renewal_notice_days"),
                "party_one": metadata.get("party_one"),
                "party_two": metadata.get("party_two"),
            },
        })

    except HTTPException:
        raise  # keep the intended 4xx/5xx instead of rewrapping as 500
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {e}")
    finally:
        if os.path.exists(temp_filepath):
            os.remove(temp_filepath)


@app.get("/")
def read_root():
    return {
        "message": "Agreement Metadata Extraction API is running.",
        "examples_loaded": len(STATE["examples"]),
    }