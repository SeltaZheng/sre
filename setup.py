from setuptools import setup, find_packages

setup(
    name="sre",
    version="1.0.1",
    description="Streamflow Rank Estimation (SRE) Model",
    author="Jeffrey D. Walker",
    author_email="jwalker@contractor.usgs.gov",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    entry_points={
        "console_scripts": [
            "sre=cli:main",
        ],
    },
    python_requires=">=3.9,<3.10",
    install_requires=[
        "torch==1.13.1",
        "torchvision==0.14.1",
        "pandas",
        "numpy<2.0.0",
        "tqdm",
    ],
    classifiers=[
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
    ],
)