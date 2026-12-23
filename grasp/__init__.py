"""GRASP: Graph-based Recursive Abstractive Summary Pyramid.

Builds a hierarchical summary graph from a long text:
segment -> encode -> graph -> relational GAT -> boundary head -> prefix-conditioned BART,
repeated until a single root summary remains.

Submodules are imported lazily so that the torch-only parts (graph, gnn, boundary)
work without transformers installed.
"""

__version__ = "0.1.0"
