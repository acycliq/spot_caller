# Build a package with:
#     python -m build
# or install editable for development with:
#     pip install -e .

from setuptools import setup, find_packages

with open("README.md", "r") as fh:
    long_description = fh.read()

# Runtime dependencies (the single source of truth; requirements.txt pulls these in via -e .).
# torch auto-detects the GPU at run time; a plain `pip install torch` gives a CUDA build on Linux.
install_deps = [
    "numpy",
    "torch",
    "pandas",
    "pyarrow",     # arrow/feather shards for the pciSeq viewer (res.save)
    "plotly",      # viz / training dashboard
    "colorlog",    # optional coloured logs (used if present)
]

setup(
    name="spot_caller",
    version="0.1.0",
    license="BSD",
    author="Dimitris Nicoloutsopoulos",
    author_email="dimitris.nicoloutsopoulos@gmail.com",
    description="A label-free gene caller for barcoded spots",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/acycliq/spot_caller",
    packages=find_packages(include=["spot_caller", "spot_caller.*"]),
    install_requires=install_deps,
    python_requires=">=3.9",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: BSD License",
        "Operating System :: OS Independent",
    ],
)
