from setuptools import setup, find_packages

setup(
    name="house_price_mlops",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "scikit-learn>=1.3.0",
        "pandas>=2.0.3",
        "numpy>=1.24.3",
    ],
    python_requires=">=3.8",
)
