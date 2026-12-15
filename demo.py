"""See gradients, training, attention, and generation without a GUI."""
import argparse
import sys
import time

from dl import CharPredictor, MLP, Value, self_attention


def trace():
    x, y = Value(2), Value(-3)
    result = (x * y + x ** 2).tanh()
    nodes = result.nodes()
    print("Forward trace:")
    for i, node in enumerate(nodes):
        print(f"  [{i}] {node.op:>5} value={node.data:+.5f}")
    result.backward()
    print("Backward trace (output to inputs):")
    for i in reversed(range(len(nodes))):
        node = nodes[i]
        print(f"  [{i}] {node.op:>5} grad ={node.grad:+.5f}")


def train(steps, delay):
    model = MLP(2, [4, 1], seed=5)
    dataset = [((-1, -1), -1), ((-1, 1), 1), ((1, -1), 1), ((1, 1), -1)]
    for epoch in range(1, steps + 1):
        predictions = [(model(x)[0], y) for x, y in dataset]
        loss = sum((prediction - y) ** 2 for prediction, y in predictions) * 0.25
        loss.backward()
        for parameter in model.parameters():
            parameter.data -= 0.1 * parameter.grad
        correct = sum((p.data >= 0) == (y > 0) for p, y in predictions)
        if epoch == 1 or epoch % 10 == 0 or epoch == steps:
            row = f"  epoch={epoch:03d}/{steps} mse={loss.data:.5f} accuracy={correct}/4"
            print(("\r" if sys.stdout.isatty() else "") + row, end="" if sys.stdout.isatty() else "\n", flush=True)
            time.sleep(delay)
    if sys.stdout.isatty():
        print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--delay", type=float, default=0.012)
    args = parser.parse_args()
    if not (1 <= args.epochs <= 10_000) or not (0 <= args.delay <= 1):
        parser.error("epochs must be 1–10000 and delay must be 0–1")
    print("Deep learning from scratch | four short experiments", flush=True)
    trace()
    print("Training an MLP on XOR:", flush=True)
    train(args.epochs, args.delay)
    _, weights = self_attention([[1, 0], [0, 1], [1, 1]], causal=True)
    print("Causal attention (row=query, column=key):")
    print("        k1     k2     k3")
    for i, row in enumerate(weights, 1):
        print(f"  q{i} | " + " ".join(f"{v:.3f}" for v in row))
    corpus = "the moon lights the lake. the lake reflects the moon. "
    model = CharPredictor().fit(corpus)
    print("Sampling from a character bigram model (temperature=0.7):")
    print("the ", end="", flush=True)
    for character in model.stream("the ", temperature=0.7, seed=4):
        print(character, end="", flush=True)
        time.sleep(args.delay)
    print()


if __name__ == "__main__":
    main()
