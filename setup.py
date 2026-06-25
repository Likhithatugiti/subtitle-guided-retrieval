from setuptools import setup, find_packages

setup(
    name="subtitle-guided-retrieval",
    version="0.1.0",
    description=(
        "Narrative-guided frame retrieval for multimodal movie review analysis. "
        "Prototype for research proposal extending Hamza, Rai & Sarkar (ICCECE 2026)."
    ),
    packages=find_packages(exclude=["tests", "notebooks", "demo", "scripts"]),
    python_requires=">=3.9",
    install_requires=[
        "sentence-transformers>=2.7.0",
        "open-clip-torch>=2.24.0",
        "faiss-cpu>=1.8.0",
        "spacy>=3.7.0",
        "pysrt>=1.1.2",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "Pillow>=10.0.0",
        "tqdm>=4.66.0",
        "streamlit>=1.35.0",
    ],
)
