import time
from sentence_transformers import SentenceTransformer
from src.audio.embedding import SR, _load_model, embed_audio

processor, model, device = _load_model()
print("MERT:", processor.sampling_rate, "Hz,", model.config.num_hidden_layers + 1,
      "layers,", model.config.hidden_size, "values, on", device)

for name in ["all-MiniLM-L6-v2", "paraphrase-multilingual-MiniLM-L12-v2"]:
    m = SentenceTransformer("sentence-transformers/" + name)
    print(name, "limit:", m.max_seq_length,
          "size:", m.get_sentence_embedding_dimension())

start = time.time()
print(embed_audio("song1.mp3").shape)
print(f"One song: {time.time() - start:.1f} s")