"""A character-level convolutional network as the value model, in place of the counts of one to three
characters into a linear classifier (article_model.ValueModel). Chosen by an admin (Admin > Value model);
off unless chosen, and only where PyTorch is installed: it is not on the shared VM.

A value is read as its characters in order (MAX_LEN at most). Each character becomes EMBED learned numbers;
filters over 2, 3, 4 and 5 characters in a row (FILTERS of each) run along the value and the strongest
response of each is kept; from those the target column is said. As with the linear model, each value of a
source column then votes.

Measured through the planner (ML_NOTES.md, 2026-10-06 and 2026-10-08): a little better on single values,
0.828 against 0.823; in the final mapping not ahead on any of five starts, 2,445 to 2,453 columns right
against 2,454, and more columns with no target placed. Here so that it can be tried on real data.
"""
import importlib.util

import numpy as np

MAX_LEN, EMBED, FILTERS, KERNELS, DROPOUT = 64, 32, 64, (2, 3, 4, 5), 0.3
EPOCHS, PATIENCE, BATCH = 40, 5, 128  # training stops when a tenth of the values, held back, is read no better for PATIENCE rounds
SEED = 0  # ponytail: one start, so a training gives the same model again; starts differ by a few columns of 2,484


def available():
    """Whether PyTorch is installed here."""
    return importlib.util.find_spec("torch") is not None


def _network(chars, classes):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(chars, EMBED, padding_idx=0)
            self.convs = nn.ModuleList(nn.Conv1d(EMBED, FILTERS, k) for k in KERNELS)
            self.drop, self.out = nn.Dropout(DROPOUT), nn.Linear(FILTERS * len(KERNELS), classes)

        def forward(self, x):
            e = self.embed(x).transpose(1, 2)  # batch, embedding, characters
            return self.out(self.drop(torch.cat([torch.relu(c(e)).max(dim=2).values for c in self.convs], dim=1)))

    return Net()


class CharCNN:
    """fit(values, y) / predict(values) / score(values, y), as the pipeline it stands in for. y: class numbers.
    Saved as its characters and its weights in plain numbers: the network is built again when first asked."""

    def _encode(self, values):
        import torch
        rows = [[self.index.get(ch, 1) for ch in str(v)[:MAX_LEN]] for v in values]
        width = max(max(map(len, rows), default=1), max(KERNELS))  # the widest filter must fit
        return torch.tensor([r + [0] * (width - len(r)) for r in rows], dtype=torch.long)

    def fit(self, values, y):
        import torch
        torch.manual_seed(SEED)
        self.index = {ch: i + 2 for i, ch in enumerate(sorted({ch for v in values for ch in str(v)[:MAX_LEN]}))}  # 0 pads, 1 is a character not seen
        order = torch.tensor(np.random.default_rng(SEED).permutation(len(values)))
        held, train = order[:len(values) // 10], order[len(values) // 10:]
        x, t = self._encode(values), torch.tensor(np.asarray(y), dtype=torch.long)
        self.shape = (len(self.index) + 2, int(t.max()) + 1)
        net = _network(*self.shape)
        opt, loss, best, since = torch.optim.Adam(net.parameters(), lr=1e-3), torch.nn.CrossEntropyLoss(), (-1.0, None), 0
        for _ in range(EPOCHS):
            net.train()
            for i in torch.randperm(len(train)).split(BATCH):
                opt.zero_grad()
                loss(net(x[train[i]]), t[train[i]]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                right = float((net(x[held]).argmax(1) == t[held]).float().mean()) if len(held) else 1.0
            if right > best[0]:
                best, since = (right, {k: v.clone() for k, v in net.state_dict().items()}), 0
            else:
                since += 1
                if since >= PATIENCE:
                    break
        self.weights = {k: v.numpy() for k, v in best[1].items()}
        return self

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k != "net"}

    def predict(self, values):
        import torch
        values = list(values)
        if not values:
            return np.array([], dtype=int)
        if not hasattr(self, "net"):
            self.net = _network(*self.shape)
            self.net.load_state_dict({k: torch.tensor(v) for k, v in self.weights.items()})
            self.net.eval()
        with torch.no_grad():
            return np.concatenate([self.net(self._encode(values[i:i + 512])).argmax(1).numpy() for i in range(0, len(values), 512)])

    def score(self, values, y):
        return float((self.predict(values) == np.asarray(y)).mean())
