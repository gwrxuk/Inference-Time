from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="inference-acceleration",
    version="0.1.0",
    author="Research Team",
    author_email="research@example.com",
    description="Inference-Time Acceleration Techniques for Reasoning-Centric LLMs",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/example/inference-acceleration",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.4.0",
        ],
        "openai": ["openai>=0.27.0"],
        "anthropic": ["anthropic>=0.3.0"],
        "vllm": ["vllm>=0.1.0"],
    },
    entry_points={
        "console_scripts": [
            "inference-accel=src.cli:main",
        ],
    },
)
