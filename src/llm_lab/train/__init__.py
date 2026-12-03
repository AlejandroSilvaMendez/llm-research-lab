"""Reproducible, resumable local pretraining engine for GEN-00.

Submodules import their heavy dependencies themselves: cache preparation runs on the data
interpreter without PyTorch, and training runs on the ROCm interpreter without PyArrow.
"""
