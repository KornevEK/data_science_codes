from setuptools import setup, find_packages

setup(
    name="arbitrage",
    version="0.1.0",
    description="Statistical Arbitrage Strategy",
    author="Techlead",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy>=1.20.0",
        "pandas>=1.3.0",
        "tqdm>=4.60.0",
        "numba>=0.53.0",
        "jupyter",
        "matplotlib",
    ],
    python_requires=">=3.8",
)
