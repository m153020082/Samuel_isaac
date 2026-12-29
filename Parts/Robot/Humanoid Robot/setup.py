

from setuptools import find_packages
from distutils.core import setup

setup(
    name='humanoid',
    version='1.0.0',
    license="BSD-3-Clause",
    packages=find_packages(),
    install_requires=['isaacgym',  # preview4
                      'wandb',
                      'DateTime',  # used for sort month
                      'tensorboard',
                      'tqdm',
                      'numpy==1.23.5',
                      'opencv-python',
                      'mujoco==2.3.6',
                      'mujoco-python-viewer',
                      'matplotlib',
                      'pynput'
                      ]
)
