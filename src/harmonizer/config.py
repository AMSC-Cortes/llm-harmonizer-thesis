from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseModel):
    project_name: str = "doc-harmonizer"

settings = Settings()
