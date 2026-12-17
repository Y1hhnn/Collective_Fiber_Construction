"""Compatibility command for the A1 cell in Figures.ipynb."""
from pathlib import Path
from ..figures import render


def draw(dest):
    render('a1',Path(dest),Path(dest)/'A1-Baselines.png')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest',type=Path)
    draw(parser.parse_args().dest)
