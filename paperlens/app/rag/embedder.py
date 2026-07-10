"""bge-m3 embeddings, loaded once per process (CPU, normalized for cosine)."""
import logging
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from paperlens.app.config.models import EMBED_MODEL

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _model():
    logger.info(f"Loading embedding model {EMBED_MODEL} (first call downloads ~2.3GB)")
    return SentenceTransformer(EMBED_MODEL, device="cpu")


def embed_documents(texts):
    vecs = _model().encode(list(texts), normalize_embeddings=True,
                           batch_size=8, show_progress_bar=False)
    return [v.tolist() for v in vecs]


def embed_query(text):
    return _model().encode([text], normalize_embeddings=True)[0].tolist()
