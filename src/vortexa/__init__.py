"""Vortexa — codebase indexing and semantic search for developers and agents."""

import os as _os

# The tokenizer's Rust thread pool is disabled when another library sets this
# before we run, which costs 3.4x on indexing batches (8.6 s -> 2.5 s for 7k
# chunks). Set here so it is in place before ``tokenizers`` is ever imported; an
# explicit "false" from the user still wins.
_os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

__version__ = "0.4.2"

__all__ = ["__version__"]
