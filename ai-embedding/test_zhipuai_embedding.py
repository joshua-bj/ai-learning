import json
import os

from zai._client import ZhipuAiClient

input_texts = [
    "美食非常美味，服务员也很友好。",
    "这部电影既刺激又令人兴奋。",
    "阅读书籍是扩展知识的好方法。"
]

client = ZhipuAiClient(api_key=os.environ["ZHIPUAI_API_KEY"])
response = client.embeddings.create(
    model="embedding-3",
    input=input_texts,
    dimensions=768
)

print("=" * 50)
print("ZhipuAI Embedding Response")
print("=" * 50)
print(f"  Model:  {response.model}")
print(f"  Input count:    {len(input_texts)}")
print(f"  Vector count:   {len(response.data)}")
print(f"  Match:          {len(response.data) == len(input_texts)}")
print("-" * 50)
for item in response.data:
    print(f"  [{item.index}] \"{input_texts[item.index]}\"")
    print(f"      first 5: {item.embedding[:5]}")
    print(f"      dim:     {len(item.embedding)}")
print("=" * 50)
