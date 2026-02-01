import os

import init_path
from config import OPENAI_BASE_URL, OPENAI_API_KEY, MODEL
# 针对内网不走代理
os.environ['NO_PROXY'] = '10.25.226.1'  # 或者设置为你的服务器IP '10.25.226.1'

from openai import OpenAI  # 然后再导入

client = OpenAI(
    base_url=OPENAI_BASE_URL,
    api_key=OPENAI_API_KEY
)

try:
    print("正在尝试直连...")
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "hi"}],
        stream=False
    )
    print("终于成功了！")
    print(response.choices[0].message.content)
except Exception as e:
    print(f"居然还是报错: {e}")