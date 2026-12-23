import itertools

import numpy as np
import pytest
import torch

from gridbp import em, engine, grids, order2
from gridbp.checkpoint import Checkpoint, OutOfTime
from gridbp.families import Energy


def ar2(n, L, seed, a=0.5, b=0.4):
    """Stationary Gaussian AR(2) with unit variance: x_i = a x_{i-1} + b x_{i-2} + noise."""
    r1 = a / (1 - b)
    s2 = 1 - a * r1 - b * (a * r1 + b)
    r = np.random.default_rng(seed)
    x = np.zeros((n, L))
    x[:, 0] = r.standard_normal(n)
    x[:, 1] = r1 * x[:, 0] + np.sqrt(1 - r1 ** 2) * r.standard_normal(n)
    for i in range(2, L):
        x[:, i] = a * x[:, i - 1] + b * x[:, i - 2] + np.sqrt(s2) * r.standard_normal(n)
    return x, (a, b, r1, s2), r


def gauss_tables(g, a, b, r1, s2):
    lk1 = -0.5 * (g[:, None] - r1 * g[None]) ** 2 / (1 - r1 ** 2) - 0.5 * np.log(2 * np.pi * (1 - r1 ** 2))
    lk2 = -0.5 * (g[:, None, None] - a * g[None, :, None] - b * g[None, None, :]) ** 2 / s2 - 0.5 * np.log(2 * np.pi * s2)
    return torch.tensor(lk1)[None], torch.tensor(lk2).reshape(1, len(g), -1)


def test_against_enumeration_on_a_tiny_chain():
    r, N, L = np.random.default_rng(0), 4, 5
    g, w = np.linspace(-1.5, 1.5, N), np.full(N, 1.0)
    lk1, lk2, mu = r.normal(size=(N, N)), r.normal(size=(N, N, N)), r.normal(size=N)
    X, al, de = r.normal(size=(2, L)), 0.8, 0.5
    res = order2.estep(torch.tensor(lk1)[None], torch.tensor(lk2).reshape(1, N, N * N), torch.tensor(g)[None], torch.tensor(w)[None], torch.tensor(X)[None],
                       al, de, log_mu=torch.tensor(mu)[None], return_means=True)
    xi = np.zeros((N, N, N))
    for s in range(2):
        p, post = 0.0, np.zeros(L)
        stat = np.zeros((N, N, N))
        for path in itertools.product(range(N), repeat=L):
            a = g[list(path)]
            lp = mu[path[0]] + lk1[path[1], path[0]] + sum(lk2[path[i], path[i - 1], path[i - 2]] for i in range(2, L))
            q = np.exp(lp - 0.5 * ((X[s] - al * a) ** 2 / de + np.log(2 * np.pi * de)).sum())
            p += q
            post += q * a
            for i in range(2, L):
                stat[path[i], path[i - 1], path[i - 2]] += q
        np.testing.assert_allclose(res.means[0, s].numpy(), post / p, rtol=1e-10)
        np.testing.assert_allclose(float(res.per_seq[0, s]), np.log(p), rtol=1e-10)
        xi += stat / p
    np.testing.assert_allclose(res.xi[0].numpy().reshape(N, N, N), xi, rtol=1e-9, atol=1e-12)


def test_a_first_order_kernel_gives_the_first_order_answer():
    G = grids.uniform(5.0, 41)
    g, w = torch.tensor(G.points)[None], torch.tensor(G.weights)[None]
    lk1, _ = gauss_tables(G.points, 0.8, 0.0, 0.8, 0.36)
    lk2 = lk1[:, :, :, None].expand(1, 41, 41, 41).reshape(1, 41, -1)
    X = torch.tensor(np.random.default_rng(1).normal(size=(1, 5, 9)))
    m = torch.tensor([[1.0, 1, 1, 1, 0]], dtype=torch.float64)
    a, b = engine.estep(lk1, g, w, X, 0.9, 0.2, m, return_means=True), order2.estep(lk1, lk2, g, w, X, 0.9, 0.2, m, return_means=True)
    assert torch.allclose(a.means, b.means, atol=1e-10) and torch.allclose(a.per_seq, b.per_seq, atol=1e-10)
    first = b.xi.reshape(1, 41, 41, 41).sum(-1)                       # all edges but the first
    assert float((a.xi - first).min()) > -1e-9 and abs(float((a.xi - first).sum()) - 4) < 1e-8
    c = order2.estep_chunked(lk1, lk2, g, w, X, 0.9, 0.2, m, seq_chunk=2, return_means=True)
    assert torch.allclose(b.xi, c.xi, atol=1e-10) and torch.allclose(b.means, c.means)


def test_gaussian_second_order_chain_against_the_closed_form():
    x, (a, b, r1, s2), r = ar2(3, 10, 2)
    al, de = 0.8, 0.36
    Y = al * x + np.sqrt(de) * r.standard_normal(x.shape)
    rho = [1.0, r1]
    for _ in range(8):
        rho.append(a * rho[-1] + b * rho[-2])
    S = np.array([[rho[abs(i - j)] for j in range(10)] for i in range(10)])
    exact = al * Y @ np.linalg.inv(al ** 2 * S + de * np.eye(10)) @ S
    G = grids.uniform(6.0, 61)
    lk1, lk2 = gauss_tables(G.points, a, b, r1, s2)
    got = order2.estep(lk1, lk2, torch.tensor(G.points)[None], torch.tensor(G.weights)[None], torch.tensor(Y)[None], al, de, return_means=True)
    np.testing.assert_allclose(got.means[0].numpy(), exact, atol=1e-7)


@pytest.fixture(scope="module")
def setup():
    """The same first-order fits for a chain with real memory (a = 0.1, b = 0.75) and one without (b = 0): two folds and all the data."""
    G = grids.uniform(5.0, 31)
    g, w = torch.tensor(G.points)[None], torch.tensor(G.weights)[None]
    out = {}
    for name, seed, a, b in (("memory", 3, 0.1, 0.75), ("none", 4, 0.7, 0.0)):
        x, _, r = ar2(120, 12, seed, a, b)
        X, al, de = x + np.sqrt(0.1) * r.standard_normal(x.shape), np.ones(120), np.full(120, 0.1)
        probs = []
        for held in (np.arange(60), np.arange(60, 120), np.arange(1)):
            t = np.setdiff1d(np.arange(120), held) if len(held) > 1 else np.arange(120)
            val = em.ScoreSet(X[held], al[held], de[held], de[held], np.zeros((len(held), 12)), np.zeros(len(held), int))
            probs.append(em.Problem((name,), X[t], al[t], de[t], val, val, 0))
        one = em.fit(Energy(8, 5.0), probs, g.expand(3, -1), w.expand(3, -1), (40, 80, 160))
        out[name] = (one, one.params_at([2] * 3), probs, g, w)
    return out


def test_the_second_order_fit_starts_at_the_first_order_one_and_its_evidence_rises(setup):
    one, p, probs, g, w = setup["memory"]
    two = order2.fit(Energy(8, 5.0), p, probs, g.expand(3, -1), w.expand(3, -1), (0, 5, 10), hidden=8)
    np.testing.assert_allclose(two.val_ev[0], one.val_ev[2], atol=1e-6)
    assert (np.diff(two.train_ev, axis=0) > -1e-8).all()


def test_the_control_never_sees_the_older_site(setup):
    _, p, probs, g, w = setup["memory"]
    fam = order2.Pair(Energy(8, 5.0), 8, 5.0)
    q = fam.init([0, 1, 2], p, "cpu", see=[0.0, 1.0, 1.0])
    q["U3"] = q["U3"] + 0.5
    lk = fam.log_k(q, g.expand(3, -1), torch.arange(31 * 31, dtype=torch.float64).expand(3, -1), w.expand(3, -1)).reshape(3, 31, 31, 31)
    spread = lk.std(-1).amax((1, 2))
    assert float(spread[0]) < 1e-12 and float(spread[1]) > 1e-3
    assert float((torch.exp(lk).permute(0, 2, 3, 1) @ w[0] - 1).abs().max()) < 1e-10


@pytest.mark.parametrize("name,order", [("memory", 2), ("none", 1)])
def test_held_out_evidence_finds_the_order(setup, name, order):
    _, p, probs, g, w = setup[name]
    got, fam, q, rep = order2.choose_order(Energy(8, 5.0), p, probs[:2], probs[2], g, w, ladder=(0, 10, 40, 80), hidden=8)
    assert got == order, rep
    assert all(v.shape[0] == 1 for v in q.values())


def test_blocks_only_bound_the_memory(setup):
    from gridbp.mstep import GEMState, gem_step
    _, p, probs, g, w = setup["memory"]
    G, W, fam = g.expand(3, -1), w.expand(3, -1), order2.Pair(Energy(8, 5.0), 8, 5.0)
    q = fam.init([0, 1, 2], p, "cpu", see=[1.0, 0.0, 1.0])
    lk = order2.table(fam, q, G, W)
    assert torch.allclose(lk, order2.table(fam, q, G, W, budget=8 * 8 * 3 * 31 * 8 * 100), rtol=0, atol=1e-13)
    pairs = torch.arange(31 * 31, dtype=torch.float64).expand(3, -1)
    xi, ne = torch.rand(3, 31, 961, dtype=torch.float64), torch.full((3,), 50.0, dtype=torch.float64)
    a, b = (gem_step(fam, q, GEMState.fresh(q, 1e-2), xi, ne, G, W, g_in=pairs, block=k)[0] for k in (None, 100))
    for k in a:
        assert torch.allclose(a[k], b[k], rtol=1e-9, atol=1e-12), k
        if k.startswith("first/") or k == "see":
            assert torch.equal(a[k], q[k]), k


def test_fits_in_several_passes_give_the_same_numbers(setup, monkeypatch):
    _, p, probs, g, w = setup["memory"]
    kw = dict(ladder=(0, 3, 6), hidden=8)
    whole = order2.choose_order(Energy(8, 5.0), p, probs[:2], probs[2], g, w, **kw)
    seen = []
    table = order2.table
    monkeypatch.setattr(order2, "table", lambda fam, q, G, W, *a: (seen.append(G.shape[0]), table(fam, q, G, W, *a))[1])
    small = order2.choose_order(Energy(8, 5.0), p, probs[:2], probs[2], g, w, budget=2 * order2.ARRAYS * 8 * 31 ** 3, **kw)
    assert max(seen) == 2 and whole[0] == small[0]
    for k in whole[2]:
        assert torch.allclose(whole[2][k], small[2][k], rtol=1e-8, atol=1e-10), k
    for k in ("gain_per_site", "se", "second_evidence", "control_evidence"):
        assert abs(whole[3][k] - small[3][k]) < 1e-10, k


def test_the_control_costs_one_column_per_point_and_gives_the_same_numbers(setup, monkeypatch):
    _, p, probs, g, w = setup["memory"]
    args, kw = (Energy(8, 5.0), p, probs, g.expand(3, -1), w.expand(3, -1), (0, 3, 6)), dict(hidden=8, see=[1.0, 0.0, 0.0])
    monkeypatch.setattr(order2, "APART", 30)
    columns, step = [], order2.gem_step
    monkeypatch.setattr(order2, "gem_step", lambda fam, q, st, xi, *a, **k: (columns.append((xi.shape[0], xi.shape[2])), step(fam, q, st, xi, *a, **k))[1])
    short = order2.fit(*args, **kw)
    assert max(c for F, c in columns if F == 2) <= 31 < max(c for F, c in columns if F == 1)
    monkeypatch.setattr(order2, "_blind", lambda q: False)
    whole = order2.fit(*args, **kw)
    np.testing.assert_allclose(short.val_ev, whole.val_ev, atol=1e-11)
    for k in whole.saved[-1]:
        assert torch.allclose(short.saved[-1][k], whole.saved[-1][k], rtol=1e-7, atol=1e-9), k


def test_groups_by_size_and_kind():
    see, big = [1.0] * 5 + [0.0] * 5 + [1.0], 1e15
    assert order2.passes(11, 101, big, see) == [slice(0, 11)]
    assert order2.passes(11, 301, big, see) == [slice(0, 5), slice(5, 10), slice(10, 11)]
    assert order2.passes(11, 301, 3 * order2.ARRAYS * 8 * 301 ** 3, see) == [slice(0, 3), slice(3, 5), slice(5, 8), slice(8, 10), slice(10, 11)]
    assert len(order2.passes(11, 301, 1.0)) == 11


def test_a_stopped_second_order_fit_goes_on_where_it_was(setup, tmp_path):
    _, p, probs, g, w = setup["memory"]
    args, kw = (Energy(8, 5.0), p, probs, g.expand(3, -1), w.expand(3, -1), (0, 3, 6)), dict(hidden=8)
    whole = order2.fit(*args, **kw)
    ticks = iter(range(100))
    with pytest.raises(OutOfTime):                                    # the clock passes the deadline in the fourth or fifth step
        order2.fit(*args, **kw, checkpoint=Checkpoint(tmp_path / "c.pt", deadline=5, clock=lambda: next(ticks)))
    back = Checkpoint(tmp_path / "c.pt")
    assert 0 < back.get("second")["it"] < 6
    again = order2.fit(*args, **kw, checkpoint=back)
    np.testing.assert_array_equal(whole.val_ev, again.val_ev)
    np.testing.assert_array_equal(whole.train_ev, again.train_ev)
    assert all(torch.equal(a[k], b[k]) for a, b in zip(whole.saved, again.saved) for k in a)
