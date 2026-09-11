"""Canonical publication labels shared by main and supplementary figures."""

PAPER_METHOD_LABELS = {
    "summit_s3": "SUMMIT (S3)",
    "summit": "SUMMIT (S4)",
    "llm_chatgpt": "ChatGPT (GPT-5.6 xhigh)",
    "llm_deepseek": "DeepSeek (v4 pro)",
    "llm_grok": "Grok (4.6 expert)",
    "real": "Real training",
    "ctgan": "CTGAN",
    "tvae": "TVAE",
    "tabddpm": "TabDDPM",
}

PRIVACY_METHODS = [
    "summit",
    "llm_chatgpt",
    "llm_deepseek",
    "llm_grok",
    "ctgan",
    "tvae",
    "tabddpm",
]

# Keep the frozen seven-method attack archive unchanged. Publication now also
# includes the independently evaluated S3 artifact from the same reporting split.
PRIVACY_VARIANTS = ["summit_s3", *PRIVACY_METHODS]
