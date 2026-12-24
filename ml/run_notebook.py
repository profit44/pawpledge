import nbformat
from nbclient import NotebookClient
p = "/workspace/petfinder-pawpledge/notebooks/pawpledge_modeling_and_validation.ipynb"
nb = nbformat.read(p, as_version=4)
client = NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": "/workspace/petfinder-pawpledge/notebooks"}})
client.execute()
nbformat.write(nb, p)
print("executed")
