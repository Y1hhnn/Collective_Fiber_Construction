"""Compatibility command for the A2 cell in Figures.ipynb."""
from pathlib import Path
from ..figures import render


def draw(folder,output):
    render('a2',Path(folder),Path(output))
