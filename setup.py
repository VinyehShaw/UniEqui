from setuptools import setup, find_packages

setup(
    name="vmfcoop",
    version="1.0.0",
    description="vMFCoOp: Towards Equilibrium on a Unified Hyperspherical Manifold for Prompting Biomedical VLMs (AAAI 2026)",
    author="Minye Shao",
    author_email="im.minye.shao@gmail.com",
    url="https://github.com/VinyehShaw/UniEqui",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
