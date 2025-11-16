from setuptools import setup, find_packages

setup(
    name="sd-vram-estimator",
    version="1.0.0",
    description="GPU vRAM estimation for diffusion models",
    packages=find_packages(),
    install_requires=[
        "pydantic>=2.0.0",
        "PyYAML>=6.0",
        "rich>=13.0.0",
        "numpy>=1.24.0",
    ],
    extras_require={
        "huggingface": ["huggingface_hub>=0.16.0"],
        "dev": ["pytest>=7.0.0", "black", "flake8"],
    },
    entry_points={
        "console_scripts": [
            "sd-vram-estimator=sd_vram_estimator.interface.cli:main",
        ],
    },
    python_requires=">=3.8",
)
