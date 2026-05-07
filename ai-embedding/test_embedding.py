from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
vector = model.encode("设备轴承温度异常")

print(f"Vector shape: {vector.shape}")
print(f"Vector dtype: {vector.dtype}")
print(f"First 10 values: {vector[:10]}")
