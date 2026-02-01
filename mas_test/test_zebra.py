from openai import OpenAI
import init_path

from config import MODEL, OPENAI_BASE_URL, OPENAI_API_KEY

client = OpenAI(base_url = OPENAI_BASE_URL, api_key = OPENAI_API_KEY)
# 流式对话
response = client.chat.completions.create(
        model="deepseek-r1-qwen3-8b",
        messages=[{"role": "user", "content": "hi"}],
        stream=False
    )
print("终于成功了！")
print(response.choices[0].message.content)