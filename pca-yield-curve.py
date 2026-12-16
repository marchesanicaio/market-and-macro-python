# Code from "PCA on the yield curve: ten Treasury yields in three numbers" by Caio Marchesani
# https://caiomarchesani.com/articles/pca-yield-curve/

import numpy as np
import pandas as pd

SERIES = {"DGS3MO": "3M", "DGS6MO": "6M", "DGS1": "1Y", "DGS2": "2Y", "DGS3": "3Y",
          "DGS5": "5Y", "DGS7": "7Y", "DGS10": "10Y", "DGS20": "20Y", "DGS30": "30Y"}
START, END = "2007-01-02", "2026-11-19"
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + ",".join(SERIES)

yields = pd.read_csv(URL, index_col=0, parse_dates=True, na_values=".").rename(columns=SERIES)
yields = yields.loc[START:END].dropna()                  # days on which all ten were published
changes = (yields.diff().dropna() * 100).round() + 0.0   # daily changes in basis points
names = list(changes.columns)
print(f"{len(yields):,} days from {yields.index[0]:%d %b %Y} to {yields.index[-1]:%d %b %Y}, {len(changes):,} daily changes")
print("standard deviation, bp a day: " + ", ".join(f"{n} {s:.2f}" for n, s in changes.std().items()))


def eigen(frame):
    """Eigenvalues, largest first, and eigenvectors of the covariance matrix. Each vector is signed to sum above zero."""
    values, vectors = np.linalg.eigh(frame.cov().to_numpy())
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    return values, vectors * np.sign(vectors.sum(axis=0))


# 1. Two yields, by the quadratic formula
c = changes[["2Y", "10Y"]].cov().to_numpy()
a, b, d = c[0, 0], c[0, 1], c[1, 1]
trace, det = a + d, a * d - b * b
root = (trace ** 2 / 4 - det) ** 0.5
print(f"\n2Y and 10Y: variances {a:.2f} and {d:.2f}, covariance {b:.2f}, correlation {b / (a * d) ** 0.5:.2f}")
print(f"trace {trace:.2f}, determinant {det:.2f}, eigenvalues {trace / 2 + root:.2f} and {trace / 2 - root:.2f}, "
      f"shares {(trace / 2 + root) / trace:.1%} and {(trace / 2 - root) / trace:.1%}")
for lam in (trace / 2 + root, trace / 2 - root):
    v = np.array([b, lam - a]) / np.hypot(b, lam - a)
    print(f"  eigenvalue {lam:.2f}: direction ({v[0]:+.2f}, {v[1]:+.2f})")

# 2. All ten
w, v = eigen(changes)
share = w / w.sum()
print(f"\ntotal variance {w.sum():.1f}; eigenvalues " + " ".join(f"{x:.1f}" for x in w))
print("share of variance, %: " + " ".join(f"{100 * x:.1f}" for x in share))
print(f"first three together {share[:3].sum():.1%}; what they leave, per yield: {(w[3:].sum() / len(w)) ** 0.5:.2f} bp a day")
print("\n      " + "".join(f"{n:>7}" for n in names))
for j in range(3):
    print(f"PC{j + 1}   " + "".join(f"{x:7.2f}" for x in v[:, j]))
print("a one-standard-deviation day in PC1, bp: " + ", ".join(f"{n} {x:.1f}" for n, x in zip(names, w[0] ** 0.5 * v[:, 0])))

# 3. What the three components track
x = changes - changes.mean()
score = pd.DataFrame(x.to_numpy() @ v, index=changes.index)
ends = changes["3M"] + changes["30Y"] - 2 * changes["3Y"]
print(f"\ncorrelations: PC1 with the average change {score[0].corr(changes.mean(axis=1)):.2f}; "
      f"PC2 with 3M minus 30Y {score[1].corr(changes['3M'] - changes['30Y']):.2f}; "
      f"PC3 with the two ends minus twice the 3Y {score[2].corr(ends):.2f}")

# 4. One day taken apart
day = pd.Timestamp("2023-03-13")
s = score.loc[day].to_numpy()
print(f"\n{day:%d %b %Y}: scores {s[0]:.1f}, {s[1]:.1f}, {s[2]:.1f}")
print("actual      " + "".join(f"{y:7.0f}" for y in changes.loc[day]))
for k in (1, 2, 3):
    print(f"first {k}     " + "".join(f"{y:7.1f}" for y in changes.mean().to_numpy() + v[:, :k] @ s[:k]))

# 5. Other samples
print()
for label, lo, hi in (("2007 to 2016", "2007", "2016"), ("2017 to 2026", "2017", "2026"),
                      ("zero-rate years", "2009-01-01", "2015-12-15")):
    part = changes.loc[lo:hi]
    pw, pv = eigen(part)
    print(f"{label:<16}{len(part):6,} days  shares {' '.join(f'{100 * z:.1f}' for z in pw[:3] / pw.sum())}  "
          f"PC1 on 3M {pv[0, 0]:.2f}, on 10Y {pv[7, 0]:.2f}")
