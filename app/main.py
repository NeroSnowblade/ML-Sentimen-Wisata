from __future__ import annotations

import io
from typing import Any, Dict, List

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile

from app.models.aspect_sentiment import AspectSentimentModel
from app.utils.analysis import build_review_dataframe, summarize_locations
from app.utils.aspect_config import ASPECTS

app = FastAPI(
    title="Aspect Sentiment API",
    description="Analisis sentimen ulasan wisata Indonesia untuk Akomodasi, Transportasi, Kuliner, dan Atraksi",
    version="0.1.0",
)

model = AspectSentimentModel()


@app.on_event("startup")
async def startup_event() -> None:
    model.ensure_ready()


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze")
async def analyze_reviews(file: UploadFile = File(...)) -> Dict[str, Any]:
    if file.filename is None:
        raise HTTPException(status_code=400, detail="File tidak memiliki nama")

    extension = file.filename.split(".")[-1].lower()
    content = await file.read()

    try:
        df = _read_input_file(content, extension)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail="Gagal membaca file") from exc

    missing_columns = {"lokasi", "review"} - set(df.columns)
    if missing_columns:
        raise HTTPException(
            status_code=400,
            detail=f"Kolom wajib hilang: {', '.join(sorted(missing_columns))}",
        )

    df = df[["lokasi", "review"]].dropna(subset=["review"])
    if df.empty:
        raise HTTPException(status_code=400, detail="Tidak ada review yang bisa dianalisis")

    predictions = model.predict(df["review"].tolist())
    review_df = build_review_dataframe(df["lokasi"], df["review"], predictions)
    summaries = summarize_locations(review_df)

    per_review: List[Dict[str, Any]] = []
    for row in review_df.itertuples(index=False):
        sentiments = {aspect: getattr(row, aspect) for aspect in ASPECTS}
        per_review.append(
            {
                "lokasi": getattr(row, "lokasi"),
                "review": getattr(row, "review"),
                "sentiments": sentiments,
            }
        )

    return {
        "metadata": {
            "total_reviews": len(per_review),
            "aspects": ASPECTS,
        },
        "per_review": per_review,
        "per_location": summaries,
    }


def _read_input_file(content: bytes, extension: str) -> pd.DataFrame:
    buffer = io.BytesIO(content)

    if extension == "csv":
        return pd.read_csv(buffer)
    if extension in {"xlsx", "xls"}:
        return pd.read_excel(buffer)

    raise ValueError("Format file tidak didukung. Harap unggah CSV atau XLSX.")
