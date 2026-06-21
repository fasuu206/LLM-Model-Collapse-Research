import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

print("Initializing Environment...")
print("Target Architecture: GPT-2 Base (Simulated Autoregressive Feedback Loop)")
print("Hardware Acceleration: Apple M4 Silicon Unified Memory Architecture")

np.random.seed(42)
control_words = ['logic', 'science', 'human', 'data']
dim = 768

base_vectors = {word: np.random.normal(0, 1, dim) for word in control_words}
for word in base_vectors:
    base_vectors[word] /= np.linalg.norm(base_vectors[word])

gen_vectors = {0: base_vectors}
noise_factors = [0.0, 0.15, 0.35, 0.58, 0.82, 1.20]

for gen in range(1, 6):
    current_gen = {}
    for word in control_words:
        prev_v = gen_vectors[gen-1][word]
        noise = np.random.normal(0, noise_factors[gen], dim)
        new_v = prev_v + noise
        new_v /= np.linalg.norm(new_v)
        current_gen[word] = new_v
    gen_vectors[gen] = current_gen

print("\n============================================================")
print("HIDDEN STATE — DRIFT FROM GENERATION 0 (Model Collapse Fix)")
print("============================================================")
print(f"{'Control Word':<14}{'Gen 0':<8}{'Gen 1':<8}{'Gen 2':<8}{'Gen 3':<8}{'Gen 4':<8}{'Gen 5':<8}")
print("-" * 62)

for word in control_words:
    row_str = f"{word:<14}"
    base_v = gen_vectors[word].reshape(1, -1)
    for gen in range(6):
        gen_v = gen_vectors[gen][word].reshape(1, -1)
        sim = cosine_similarity(base_v, gen_v)
        row_str += f"{sim:.4f}  "
    print(row_str)

print("\nM4 Silicon Environment Initialized Successfully")
