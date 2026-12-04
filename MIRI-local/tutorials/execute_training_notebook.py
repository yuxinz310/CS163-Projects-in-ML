"""Execute the tutorial inside an existing GPU allocation and save its outputs.

Usage: python tutorials/execute_training_notebook.py
Requires the fitting environment plus requirements-tutorial.txt.
"""
from pathlib import Path
import json
import sys
import tempfile
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager


def main():
    path = Path(__file__).with_name('MIRI_injection_tutorial.ipynb')
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            cell.outputs = []
            cell.execution_count = None
    with tempfile.TemporaryDirectory(prefix='miri-notebook-kernel-') as tmp:
        kernel = Path(tmp) / 'miri'
        kernel.mkdir()
        (kernel/'kernel.json').write_text(json.dumps({
            'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
            'display_name': 'MIRI training', 'language': 'python'}))
        manager = KernelManager(kernel_name='miri',
            kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp]))
        client = NotebookClient(notebook, timeout=10800, startup_timeout=120,
            km=manager, resources={'metadata': {'path': str(path.parent)}})
        def save_progress(**kwargs):
            nbformat.write(notebook, path)
            print('Saved notebook progress', flush=True)
        client.on_cell_executed = save_progress
        try:
            client.execute()
        finally:
            nbformat.write(notebook, path)
    errors = [o for c in notebook.cells if c.cell_type == 'code'
              for o in c.outputs if o.output_type == 'error']
    if errors:
        raise RuntimeError('Notebook has failed cells; inspect saved outputs.')
    print('Training notebook completed:', path, flush=True)


if __name__ == '__main__':
    main()
