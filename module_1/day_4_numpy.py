import numpy as np

images = [np.random.randint(0, 256, size=(64, 64, 3)) for _ in range(4)]

batch_hwc = np.stack(images, axis=0)
print(batch_hwc.shape)

batch_chw = batch_hwc.transpose(0, 3, 1, 2)
print(batch_chw.shape)

batch_flat = batch_chw.reshape(4, -1)
print(batch_chw.shape)


embeddings = np.random.randn(2, 5, 8)
sentence_vectors = embeddings.mean(axis=1)
print('\n', sentence_vectors.shape)

single_token = np.ones((8,))
single_token = np.expand_dims(single_token, axis=(0, 1))
print(single_token.shape)

single_token = np.squeeze(single_token, axis=(0, 1))
print(single_token.shape)