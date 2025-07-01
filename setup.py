from setuptools import setup, find_packages


setup(
    name="Matryoshka Language Model",
    version="0.0.1",
    install_requires=[
        "dataclasses",
        "torch",
        "transformers>=4.44.1",
        "accelerate",
    ],
    packages=find_packages(
        "Docs",
        "Examples",
    )
)