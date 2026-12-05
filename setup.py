from setuptools import setup, find_packages

setup(
    name="glmhmm",
    version="0.1.0",
    description="Homogeneous, Heterogeneous, and Autoregressive GLM-HMM for Python",
    author="M.A.O.",
    packages=find_packages(),
    install_requires=[
        "numpy<2.0.0",
        "scipy>=1.7.0"
    ],
    python_requires=">=3.7",
)