"""Controls for the five-session diagnostic."""

import unittest
from itertools import product

import numpy as np
import state_v26 as st


class StateTest(unittest.TestCase):
    def test_valid_pairs_and_row_order(self):
        a = np.array([[0, 0, 1, 0, 0], [1, 1, 0, 1, 1], [-1, 1, 0, 1, 1], [0, 0, 1, 0, -1]])
        x, phi = st.measurements(a)
        np.testing.assert_allclose(phi, [1, -1, -1, 1])
        np.testing.assert_allclose(x, np.arcsin(2 * np.array([1 / 3, 0.5, 0.5, 0.5, 2 / 3]) - 1))
        b, c = st.measurements(a[::-1])
        np.testing.assert_equal(x, b)
        np.testing.assert_equal(phi, c)
        with self.assertRaises(ValueError):
            st.measurements(np.column_stack([a, np.ones(4)]))

    def test_forward_backward_matches_enumeration(self):
        obs = np.array([[0.3, 0.6, 0.9], [1.0, 0.1, 0.3], [0.2, 0.5, 0.3], [0.2, 0.9, 0.8]])
        counts = np.zeros_like(obs)
        for seq in product(range(3), repeat=4):
            p = st.PI[seq[0]] * obs[0, seq[0]]
            for k in range(1, len(seq)):
                p *= st.P[seq[k - 1], seq[k]] * obs[k, seq[k]]
            counts[np.arange(4), seq] += p
        np.testing.assert_allclose(st.posterior(obs), st.normalize(counts), atol=1e-14)

    def test_reset_and_zero_memory(self):
        r = np.random.default_rng(17)
        x, q = r.normal(size=(50, 5)), r.normal(size=(50, 4))
        model = st.fit(x[:40], q[:40])
        h = (x[40:], q[40:])
        s, p = model.predict(h, h)
        np.testing.assert_allclose(p.sum(axis=1), 1)
        rev = tuple(a[::-1] for a in h)
        t, _ = model.predict(rev, rev)
        for name in s:
            np.testing.assert_allclose(s[name], t[name][::-1])
        z = h[0].copy()
        z[:, :3] *= -1
        q2 = h[1].copy()
        q2[:, :3] *= -1
        u, _ = model.predict((z, q2), h)
        np.testing.assert_allclose(s["memoryless"], u["memoryless"])
        self.assertGreater(np.abs(s["learned"] - u["learned"]).max(), 1e-4)

    def test_symmetric_evidence(self):
        z = np.zeros((3, 5))
        q = np.zeros((3, 4))
        _, p = st.filter_day(z, q, st.RHO)
        np.testing.assert_allclose(p[:, 0], p[:, 2])
        x = np.tile(np.array([0, 0, 0, 0, 1.0]), (3, 1))
        for v in [-1, 1]:
            s, _ = st.filter_day(x, q + v, st.RHO)
            self.assertTrue((s * v > 0).all())


if __name__ == "__main__":
    unittest.main()
