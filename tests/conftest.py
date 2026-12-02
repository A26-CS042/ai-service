"""Konfigurasi isolasi unit test agar pytest tidak melakukan panggilan API eksternal (Voyage AI / LLM)."""

import os

os.environ["EMBEDDING_PROVIDER"] = "local_tfidf"
os.environ["VOYAGE_API_KEY"] = ""
os.environ["EMBEDDING_API_KEY"] = ""
os.environ["LLM_API_KEY"] = ""
