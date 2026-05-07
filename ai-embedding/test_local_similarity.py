import numpy as np
from sentence_transformers import SentenceTransformer


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


input_texts = [
    "美食非常美味，服务员也很友好。",
    "这家餐厅的菜品很好吃，服务态度也不错。",
    "这家餐厅的菜品很难吃，服务态度还不错。",
    "这家餐厅的菜品很难吃，服务态度还不好。",
    "这部电影既刺激又令人兴奋。",
    "这部电影既无聊，演员的演技还很差。",
]

model = SentenceTransformer("all-MiniLM-L6-v2")
vectors = model.encode(input_texts)

print("=" * 60)
print("Embedding Cosine Similarity (all-MiniLM-L6-v2)")
print("=" * 60)
print("Input texts:")
for i, text in enumerate(input_texts):
    print(f"  [{i}] {text}")
print()

# Print empty header cell (6 chars wide) for the row label column
print(f"{'':>6}", end="")
for j in range(len(input_texts)):
    print(f"{'[' + str(j) + ']':>8}", end="")
print()
print("-" * (6 + 8 * len(input_texts)))

for i in range(len(input_texts)):
    print(f"[{i}]  ", end="")
    for j in range(len(input_texts)):
        sim = cosine_similarity(vectors[i], vectors[j])
        # Print similarity right-aligned in 8 chars, 4 decimal places, no newline
        print(f"{sim:>8.4f}", end="")
    print()

print("=" * 60)
print()
print("Observations:")
print(f"  [0] vs [1] (similar meaning): {cosine_similarity(vectors[0], vectors[1]):.4f}")
print(f"  [0] vs [2] (different topic): {cosine_similarity(vectors[0], vectors[2]):.4f}")
print()
if cosine_similarity(vectors[0], vectors[1]) > cosine_similarity(vectors[0], vectors[2]):
    print("  => Similar texts have higher similarity score.")
else:
    print("  => Unexpected: similar texts do NOT have higher similarity score.")
