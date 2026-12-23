## Current Approach: Heirarchial Graph RAG Generation

Approach is to generate a graph gneeration model
that text large text content as single node and in return gives


heirarchial graph of text bottom level paras/lines in input large text one level above is summary of these nodes and one level above is summary of these summary nodes and so on and in top there is summary of all summary nodes

Single full model is difficult what we can do is one model that takes x amount of text and gives summaries => joining their summareis to bigger summary

![alt text](image.png)


## Second Approach using a decoder with GNN
# GRASP-RAG: Graph-based Recursive Abstractive Summary Pyramid for Retrieval-Augmented Generation

Encode each node's text into a vector with a sentence encoder.
Message passing: the GNN updates each vector using its neighbours, so a node carries document context.
Cluster: the GNN assigns neighbouring nodes to parent nodes.
Generate: the decoder writes each parent's summary from its children's text, with the parent's GNN vector as extra conditioning (for example, projected into a few prefix tokens).
Repeat with the summaries as the new nodes until one root remains.

![alt text](image-1.png)


Components

Stage	Choice	Input → output
Segmenter	Split on paragraphs, then split very long ones by sentence	Text → N nodes
Encoder	all-MiniLM-L6-v2, frozen at first	Node text → 384-d vector
Graph builder	Previous/next edges, plus 5 nearest neighbours by cosine similarity	Vectors → typed graph
GNN	Relational GAT, 3 layers, 8 heads, residuals and layer norm	Vectors → 384-d context vectors
Boundary head	Small MLP on each adjacent pair	Vector pair → probability of a group break
Decoder	BART-base with a projection from 384-d to 8 prefix tokens (768-d each)	Group text + prefix → summary

Grouping rules

The boundary head replaces the DiffPool idea from earlier, because it keeps text order by design. For each group:

Use 2 to 6 children, merging any leftover single node into its neighbour.
Keep the combined text under about 1,000 tokens, within BART's input limit.
Average the children's GNN vectors with attention weights to form the prefix input.

Inference loop

nodes = segment(text)
while len(nodes) > 1:
    x = encode(nodes)
    h = gnn(x, build_edges(x))
    groups = split(nodes, boundary_head(h))
    parents = [decode(g.text, prefix(pool(h[g]))) for g in groups]
    link(parents, groups)
    nodes = parents
return graph

Training

Fine-tune BART on body-to-abstract pairs from arXiv.
Train the GNN and boundary head on section breaks, using documents with headings preserved.
Train the prefix projection with BART frozen, then fine-tune jointly.

The loss is L = L_summary + λ · L_boundary. Grouping is a yes/no decision, so the summary loss can't train the boundary head. It reaches the GNN only through the prefix.

Evaluation

Grouping: boundary F1 and WindowDiff.
Summaries: ROUGE and BERTScore for the root, plus a factual consistency check for every parent against its children.
Ablations: remove the GNN prefix, the similarity edges, and the learned grouping, one at a time.