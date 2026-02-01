from pathlib import Path

# --- 1. 确定路径 ---
# Path(__file__) 获取当前文件 (logger_config.py) 的绝对路径
# .parent 是 config 文件夹
# .parent.parent 就是项目根目录 (MAS)
import sys
from pathlib import Path

# 1. 获取当前文件的绝对路径
current_file = Path(__file__).resolve()
# 2. 向上回溯，直到找到项目根目录的标志
# 标志可以是：.git 文件夹、pyproject.toml、或者你项目特有的文件（比如 README.md）
# 这里假设你的项目根目录有一个 .git 文件夹，或者有一个特定的配置文件
project_root = None
for parent in current_file.parents:
    # 判断条件：如果父目录下存在某个标志性文件，就认为这是根目录
    # 例如：检查是否存在 .git 或者 pyproject.toml 或者 config.py
    if (parent / ".git").exists() or (parent / "config").exists():
        project_root = parent
        break
# 3. 将根目录加入 sys.path（如果还没加入的话）
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

PROJECT_ROOT = project_root