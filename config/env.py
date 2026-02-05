import os
import dotenv
from .root_path import PROJECT_ROOT

dotenv.load_dotenv(f"{PROJECT_ROOT}/config/API_KEY.env") # 加载当前目录下的.env文件  # pyright: ignore[reportUndefinedVariable]
os.environ['OPENAI_API_KEY'] = os.getenv("OPENAI_API_KEY")
os.environ['OPENAI_BASE_URL'] = os.getenv("OPENAI_BASE_URL")

NO_PROXY = os.getenv('NO_PROXY')

MODEL = os.getenv('MODEL')
OPENAI_BASE_URL = os.getenv('OPENAI_BASE_URL')
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')