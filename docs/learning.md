# Deep learning and language models, from scratch

Four terminal experiments link scalar calculus to small neural networks, attention, and text generation. Python 3.10+ and NumPy are the only requirements. No models or datasets are downloaded.

## Run

```sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover
```

The demo shows a forward and backward trace, a network learning XOR, a table of causal attention weights, and one character at a time sampled from a tiny corpus. An interactive terminal rewrites the training line; redirected output uses newlines. Pass `--delay 0` for a quick test or `--epochs 120` to watch longer.

## From operations to gradients

Each scalar operation creates a node with a forward value and an edge to each operand. An edge stores the local derivative evaluated in the forward pass. For example, for z = xy, the derivatives at the two incoming edges are y and x. Start the result's gradient at one and walk the graph in reverse topological order. For each edge from z to x, add `z.grad * dz/dx` to `x.grad`. Adding matters: a reused value affects the result along more than one path. At zero, ReLU uses the chosen subgradient zero. The tests compare analytical gradients with central finite differences.

## From neurons to a trainable network

A neuron computes a weighted sum plus a bias. Hidden layers apply tanh; the final layer is linear. Mean squared error is the average of `(prediction - target)²`; SGD subtracts the learning rate multiplied by each computed gradient. The XOR example uses a whole-batch gradient on four examples to make the loss and accuracy easy to inspect.

## From token vectors to attention

For a token matrix X, form Q = XWq, K = XWk, and V = XWv. The unnormalized score for token i attending to j is the dot product of qᵢ and kⱼ divided by √dₖ. A causal mask assigns future positions negative infinity. Row-wise softmax turns scores into weights: `exp(sᵢ - max(s)) / sum(exp(s - max(s)))`. Subtracting the row maximum limits overflow without changing the result. Each row of the output is the weighted average of value rows. The demo uses identity projections, and attention is a standalone NumPy forward pass.

## From character pairs to generated text

The tokenizer sorts observed Unicode characters into reproducible IDs and reserves zero for padding. The predictor counts adjacent character transitions, adds a small positive pseudocount, then samples from `softmax(log(counts) / T)`. Lower temperatures favor common transitions; higher ones flatten the distribution. Pad IDs are never sampled. A fixed seed makes the demo reproducible. This is a **bigram baseline**, not a trained Transformer: it shows the minimum tokenization and generation loop without hiding it behind a larger model.

## Reading map

- `dl/autograd.py`: graph traversal and differentiation
- `dl/nn.py`: neurons, layers, and MLPs
- `dl/attention.py`: projections, scaling, masking, normalization
- `dl/tokenizer.py` and `dl/generate.py`: vocabulary and streaming sampler

Design reading: [micrograd](https://github.com/karpathy/micrograd), [Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero), [minGPT](https://github.com/karpathy/minGPT), and [nanoGPT](https://github.com/karpathy/nanoGPT). The implementations here are original and use no code from those projects.

## Reviewing the initial PRs

The three changes target `main` independently to keep each diff focused. Merge core first, then the demo, then tests and documentation. The demo and tests require the core modules to be present.
