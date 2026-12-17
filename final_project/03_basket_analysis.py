"""
03 - Market basket analysis (Part B, step 1)

Basket = everything one customer bought on one day. Window: 2020-06-02 .. 2020-08-25
(12 weeks, before every target week, so the rules cannot leak target-week purchases).
Rules are mined at the attribute level, not the article level:
  product group | product type | "type | colour | pattern" combination
  support(A)      = share of baskets containing A
  confidence(A>B) = share of baskets with A that also contain B
  lift(A>B)       = confidence / support(B)   (>1: bought together more often than chance)
Rules describe co-occurrence only ("bought together"), not cause and effect.
Pairs are counted exactly with a sparse basket x attribute matrix (B^T B), so no sampling is needed.

Outputs: results/B_rules_{group,type,combo}.csv, B_top_rules.png; final_data/fp/rules_type.parquet
"""
import os
import numpy as np, pandas as pd, scipy.sparse as sp
from common import *

tx = pd.read_parquet(os.path.join(DATA, "tx.parquet"), columns=["day", "cust", "art"])
tx = tx[(tx.day >= day(RULES_WINDOW[0])) & (tx.day <= day(RULES_WINDOW[1]))]
arts = pd.read_parquet(os.path.join(DATA, "articles.parquet"))
bid = tx.groupby(["cust", "day"]).ngroup().values; nb = bid.max() + 1
items_per = np.bincount(bid)
log(f"{len(tx):,} purchases in {nb:,} baskets | avg {items_per.mean():.2f} items | "
    f"{(items_per > 1).mean():.0%} of baskets have 2+ items")

combo = (arts.product_type_name + " | " + arts.colour_group_name + " | " + arts.graphical_appearance_name).values
LEVELS = {"group": (arts.product_group_name.values, 500), "type": (arts.product_type_name.values, 200),
          "combo": (combo, 100)}
summary = {}
for lvl, (vals, min_pair) in LEVELS.items():
    codes, names = pd.factorize(vals[tx.art.values])
    M = sp.csr_matrix((np.ones(len(bid), np.float32), (bid, codes)), shape=(nb, len(names)))
    M.data[:] = 1; M.sum_duplicates(); M.data[:] = 1                        # presence per basket
    cnt = np.asarray(M.sum(0)).ravel()
    co = (M.T @ M).tocoo()
    keep = (co.row != co.col) & (co.data >= min_pair)
    a, b, n = co.row[keep], co.col[keep], co.data[keep]
    r = pd.DataFrame({"antecedent": names[a], "consequent": names[b], "baskets_together": n.astype(int),
                      "support": n / nb, "confidence": n / cnt[a], "lift": (n / cnt[a]) / (cnt[b] / nb),
                      "support_antecedent": cnt[a] / nb, "support_consequent": cnt[b] / nb})
    r = r.sort_values("lift", ascending=False).reset_index(drop=True)
    r.round(5).to_csv(os.path.join(RES, f"B_rules_{lvl}.csv"), index=False)
    summary[lvl] = r
    log(f"{lvl}: {len(names):,} values, {len(r):,} rules with {min_pair}+ baskets together")
    if lvl == "type": r.to_parquet(os.path.join(DATA, "rules_type.parquet"), index=False)

# plain-English examples
log("\nTop product-type rules (support >= 0.1% of baskets, by lift):")
top = summary["type"][summary["type"].support >= 0.001].head(12)
for _, x in top.iterrows():
    print(f"  {x.antecedent} -> {x.consequent}: {x.confidence:.0%} of baskets with {x.antecedent} also have "
          f"{x.consequent}; that is {x.lift:.1f}x the usual rate (support {x.support:.2%})")
log("\nTop group-level rules:")
for _, x in summary["group"].head(5).iterrows():
    print(f"  {x.antecedent} -> {x.consequent}: confidence {x.confidence:.0%}, lift {x.lift:.2f}")
log("\nTop type|colour|pattern rules (support >= 0.05%):")
for _, x in summary["combo"][summary["combo"].support >= 0.0005].head(6).iterrows():
    print(f"  [{x.antecedent}] -> [{x.consequent}]: confidence {x.confidence:.0%}, lift {x.lift:.1f}")

plt = style()
t = summary["type"][(summary["type"].support >= 0.001) & (summary["type"].antecedent != "Unknown")
                    & (summary["type"].consequent != "Unknown")].head(30)          # "Unknown" = unlabelled type
t = t[[a < b for a, b in zip(t.antecedent, t.consequent)] | (t.index < 0)].head(14)   # one direction per pair
fig, ax = plt.subplots(figsize=(9, 5)); yy = np.arange(len(t))
ax.barh(yy, t.lift.values, color=BLUE, height=0.62)
for y_, (_, x) in zip(yy, t.iterrows()):
    ax.text(x.lift + 0.3, y_, f"confidence {x.confidence:.0%}", va="center", fontsize=8.5, color=INK)
ax.set_yticks(yy); ax.set_yticklabels([f"{x.antecedent}  →  {x.consequent}" for _, x in t.iterrows()], fontsize=9)
ax.invert_yaxis(); ax.grid(axis="y", visible=False); ax.set_xlim(0, t.lift.max() * 1.3)
ax.set_xlabel("Lift (how many times more often bought together than by chance)")
save_fig(plt, "B_top_rules.png", "Products bought in the same basket (association, not cause)")
log("done")
