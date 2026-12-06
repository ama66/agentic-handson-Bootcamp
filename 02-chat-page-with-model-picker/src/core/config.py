from pydantic_settings import BaseSettings, SettingsConfigDict

class Config(BaseSettings):
    OPENAI_API_KEY: str
    GROQ_API_KEY: str
    GOOGLE_API_KEY: str

    # reads the course .env (one folder up) when you run it with uv; Docker passes the keys in directly
    model_config = SettingsConfigDict(env_file=("../.env", ".env"), extra="ignore")

config = Config()
