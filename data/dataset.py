from datasets import load_dataset
# import json

# 1. 加载干扰模式（distractor）的训练集
# 第一次运行会自动下载（约几百MB），之后会缓存到本地 ~/.cache/huggingface/datasets/
dataset = load_dataset("hotpot_qa", "distractor", split="train")

# 2. 查看数据集信息
# print(dataset)
# 输出类似：Dataset({
#     features: ['id', 'question', 'answer', 'type', 'level', 'supporting_facts', 'context'],
#     num_rows: 90447
# })

# 3. 查看一条具体的数据（Index 0）
# example = dataset[0]

# print("="*50)

# print(f"问题 (Question): {example['question']}")
# print(f"答案 (Answer): {example['answer']}")
# print(f"问题类型 (Type): {example['type']}") # 比如 'bridge', 'comparison'
# print(f"难度 (Level): {example['level']}")   # 比如 'medium', 'hard'

# # 4. 查看上下文（Context）- 这是一个字典，包含标题和内容
# print(f"\n涉及的文章标题: {example['context']['title']}")
# # 输出类似: ['Radio City (Indian radio station)', 'History of Albanian football', ..., 'Arthur's Magazine', ...]

# # 5. 查看支持事实（Supporting Facts）- 这是标准答案所在的坐标
# print(f"\n支持事实 (Supporting Facts):")
# print(f"  标题: {example['supporting_facts']['title']}")
# print(f"  句子ID: {example['supporting_facts']['sent_id']}")
