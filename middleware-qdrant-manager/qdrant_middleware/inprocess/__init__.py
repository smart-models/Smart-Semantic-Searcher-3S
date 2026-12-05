"""In-process embedding for the CPU-only mini profile.

Every profile imports the submodules (``core.config`` reads ``profile``, the app
factory reads ``client``), but none of them imports FastEmbed, tokenizers or
huggingface_hub at module level: those load lazily where they are used, so they
stay optional in the standard image. Keep this file free of submodule imports.
"""
