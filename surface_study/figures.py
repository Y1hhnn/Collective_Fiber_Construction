"""Execute the versioned figure notebook in IPython, including on socket-free hosts."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT/'Figures.ipynb'


def render(section=None,source=None,output=None,save_notebook=False):
    import matplotlib
    matplotlib.use('Agg')
    import nbformat
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    if save_notebook and (section or source or output):
        raise ValueError('Only a complete run with repository data can update the notebook')
    notebook = nbformat.read(NOTEBOOK,as_version=4)
    shell = InteractiveShell.instance()
    shell.user_ns.update(REPOSITORY=ROOT, SOURCE=source, OUTPUT=output)
    number = 0
    for cell in notebook.cells:
        if cell.cell_type!='code' or (section and section not in cell.metadata.tags
                                     and 'setup' not in cell.metadata.tags):
            continue
        number += 1
        with capture_output() as capture:
            result = shell.run_cell(cell.source,store_history=False)
        result.raise_error()
        cell.execution_count = number
        cell.outputs = [nbformat.v4.new_output('display_data',data=o.data,metadata=o.metadata)
                        for o in capture.outputs]
        if 'setup' not in cell.metadata.tags and not any('image/png' in x.data for x in cell.outputs):
            raise ValueError('Expected a rendered figure')
    if save_notebook:
        nbformat.validate(notebook)
        nbformat.write(notebook,NOTEBOOK)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save-notebook',action='store_true',help='Replace embedded cell outputs too')
    render(save_notebook=parser.parse_args().save_notebook)
