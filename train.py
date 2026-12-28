import numpy as np
import networkx as nx
from auto_grad import Tensor
from gnn import GCN
from optim import AdamW


def load_karate() -> tuple[Tensor, np.ndarray, np.ndarray, np.ndarray]:
    G = nx.karate_club_graph()
    n = G.number_of_nodes()

    src_temp, dst_temp = np.array(G.edges).T
    src = np.concatenate([src_temp, dst_temp])
    dst = np.concatenate([dst_temp, src_temp])

    y = np.array([0 if G.nodes[i]["club"] == "Mr. Hi" else 1 for i in range(n)])
    X = Tensor(np.eye(n))

    return X, src, dst, y

def cross_entropy(logits: Tensor, y: np.ndarray, idx: np.ndarray) -> Tensor:
    l = logits.gather(idx)
    z = l - l.max(axis=1, keepdims=True)
    log_probs = z - z.exp().sum(axis=1, keepdims=True).log()
    t = np.eye(2)[y[idx]]
    picked = (log_probs * t).sum(axis=1)
    loss = -picked.sum() / len(idx)
    return loss

def train_step(model: GCN, opt: AdamW, X: Tensor, src: np.ndarray, dst: np.ndarray,
               y: np.ndarray, idx: np.ndarray) -> float:
    logits = model(X, src, dst)
    loss = cross_entropy(logits, y, idx)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return float(loss.data)

def train(model: GCN, opt: AdamW, X: Tensor, src: np.ndarray, dst: np.ndarray,
          y: np.ndarray, idx: np.ndarray, epochs: int) -> None:
    for epoch in range(1, epochs + 1):
        loss = train_step(model, opt, X, src, dst, y, idx)
        if epoch % 20 == 0:
            print(f"epoch {epoch:3d}  loss {loss:.4f}")

def accuracy(model: GCN, X: Tensor, src: np.ndarray, dst: np.ndarray, y: np.ndarray, idx: np.ndarray) -> float:
    pred = model(X, src, dst).data.argmax(axis=1)
    test = [i for i in range(len(y)) if i not in idx]
    correct = sum(pred[i] == y[i] for i in test)
    return correct / len(test)

if __name__ == "__main__":
    X, src, dst, y = load_karate()
    idx = np.array([0, 33])
    model = GCN(d_in=34, d_hidden=16, num_layers=2, d_out=2)
    opt = AdamW(model.parameters(), lr=0.01, weight_decay=5e-4)
    init_loss = cross_entropy(model(X, src, dst), y, idx)
    print(f"epoch   0  loss {float(init_loss.data):.4f}")
    train(model, opt, X, src, dst, y, idx, epochs=200)
    print(f"test accuracy {accuracy(model, X, src, dst, y, idx):.2%}")