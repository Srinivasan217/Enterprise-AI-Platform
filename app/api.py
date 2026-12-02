from fastapi import FastAPI

app = FastAPI(
    title="Enterprise AI Platform",
    description="API services for the Enterprise AI Platform.",
    version="0.1.0",
)


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}
