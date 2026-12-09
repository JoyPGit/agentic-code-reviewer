
from fastapi import FastAPI
from starlette import status

app = FastAPI()


@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    return {"status": "ok"}

@app.post("/reviews", status_code=status.HTTP_200_OK)
async def health_check():
    return {"status": "ok"}

@app.post("/reviews/resume", status_code=status.HTTP_200_OK)
async def health_check():
    return {"status": "ok"}
