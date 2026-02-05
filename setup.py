from setuptools import setup, find_packages


setup(
    name="CoLM",
    version="0.0.1",
    install_requires=[
        "torch",
        "torchdata>=0.8.0",
        "transformers>=4.44.1",
        "accelerate",
        "datasets>=2.21.0",
        "tensorboard",
        "tiktoken",
        "blobfile",
        "tabulate",
        "wandb",
        "deepspeed",
        "flash_attn",
        "tomli>=1.1.0; python_version < '3.11'",
    ],
    packages=find_packages(
        exclude=[
            "Docs",
            "Examples",
        ]
    )
)
