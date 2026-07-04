from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    app_name: str = "AI Respiratory Diagnostics System"
    log_level: str = "INFO"
    model_path: str = "model.joblib"
    data_dir: str = "data"
    
    class Config:
        env_file = ".env"

settings = Settings()
