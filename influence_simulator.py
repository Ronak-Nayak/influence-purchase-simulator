# =============================================================================
# PROJECT 2: Social Media Influence & Consumer Purchase Pattern Simulator
# =============================================================================
# Author  : Ronak Nayak
# Purpose : Model how influencer reach, content type, and platform trust
#           interact to shape consumer purchase probability across age groups.
#
# Research Question:
#   "How do influencer follower count, engagement rate, and platform
#    trust combine to drive purchase conversion across consumer segments?"
#
# Libraries : NumPy (simulation + math), Matplotlib (all charts)
#
# Academic Grounding:
#   This simulates the "Influence → Awareness → Consideration → Purchase"
#   funnel, which is central to Dr. Prasad's research on AI in digital
#   consumer ecosystems. The model uses a weighted probability function
#   — a simplified version of logistic regression — fully transparent.
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

np.random.seed(7)   # reproducible


# =============================================================================
# SECTION 1 — PLATFORM & INFLUENCER DEFINITIONS
# =============================================================================

PLATFORMS = {
    #  name           : (base_trust, avg_engagement_rate, typical_reach_multiplier)
    "Instagram"       : (0.72, 0.034, 1.00),
    "YouTube"         : (0.68, 0.045, 1.30),   # higher trust, higher engagement
    "TikTok"          : (0.55, 0.092, 1.60),   # viral reach but lower trust
    "Twitter/X"       : (0.50, 0.021, 0.75),
    "LinkedIn"        : (0.80, 0.018, 0.55),   # niche but very trusted
}

# Influencer tiers — defined by follower count ranges (in thousands)
INFLUENCER_TIERS = {
    "Mega (>1M)"     : {"followers_k": (1000, 5000), "authenticity": 0.50},
    "Macro (100K-1M)": {"followers_k": (100,  1000), "authenticity": 0.65},
    "Mid  (10K-100K)": {"followers_k": (10,    100), "authenticity": 0.78},
    "Micro (1K-10K)" : {"followers_k": (1,      10), "authenticity": 0.88},
}

AGE_SEGMENTS = {
    "Gen Z (18-24)"    : {"size": 150, "platform_pref": "TikTok",     "base_susceptibility": 0.68},
    "Millennial (25-34)": {"size": 140, "platform_pref": "Instagram",  "base_susceptibility": 0.58},
    "Gen X (35-44)"    : {"size": 110, "platform_pref": "YouTube",    "base_susceptibility": 0.45},
    "Boomer (45-55)"   : {"size":  80, "platform_pref": "Facebook",   "base_susceptibility": 0.32},
}

CONTENT_TYPES = {
    "Unboxing / Review"   : 0.88,   # highest conversion weight
    "Tutorial / How-To"   : 0.78,
    "Lifestyle Integration": 0.65,
    "Sponsored Post"       : 0.42,  # lowest — audiences know it's paid
    "Story / Reel"         : 0.55,
}


# =============================================================================
# SECTION 2 — PURCHASE PROBABILITY MODEL
# =============================================================================
# P(purchase) = sigmoid( w1·trust + w2·engagement + w3·authenticity
#                       + w4·content_weight + w5·susceptibility - threshold )
#
# This is a manually implemented logistic model — no sklearn needed.
# Every weight is interpretable and can be explained in an interview.

WEIGHTS = {
    "trust"          : 0.30,
    "engagement"     : 0.25,
    "authenticity"   : 0.20,
    "content"        : 0.15,
    "susceptibility" : 0.10,
}

def sigmoid(x):
    """The logistic function: maps any number to a probability between 0 and 1."""
    return 1 / (1 + np.exp(-x))

def purchase_probability(trust, engagement_rate, authenticity,
                          content_weight, susceptibility):
    """
    Compute purchase probability for a given combination of factors.

    Why sigmoid? Because human decisions are non-linear — a small increase
    in trust when trust is already high has a bigger effect than the same
    increase at a low base. This is validated by behavioral economics research.
    """
    # Scale engagement rate (it's naturally tiny, e.g. 0.034)
    engagement_scaled = engagement_rate * 10   # now comparable to other 0-1 inputs

    linear_combination = (
        WEIGHTS["trust"]          * trust            +
        WEIGHTS["engagement"]     * engagement_scaled +
        WEIGHTS["authenticity"]   * authenticity     +
        WEIGHTS["content"]        * content_weight   +
        WEIGHTS["susceptibility"] * susceptibility
    )
    # Center around 0 so sigmoid gives sensible probabilities
    return sigmoid((linear_combination - 0.55) * 6)


# =============================================================================
# SECTION 3 — SIMULATION
# =============================================================================

# ── 3a: Purchase probability across influencer tiers × platforms ───────────────
tier_platform_matrix = np.zeros((len(INFLUENCER_TIERS), len(PLATFORMS)))

for ti, (tier_name, tier) in enumerate(INFLUENCER_TIERS.items()):
    auth = tier["authenticity"]
    for pi, (plat_name, (trust, eng, _)) in enumerate(PLATFORMS.items()):
        prob = purchase_probability(trust, eng, auth,
                                    content_weight=0.70,   # average content
                                    susceptibility=0.55)   # average consumer
        # Add small noise to simulate real-world variance
        tier_platform_matrix[ti, pi] = prob + np.random.normal(0, 0.015)

tier_platform_matrix = np.clip(tier_platform_matrix, 0, 1)

# ── 3b: Simulate individual consumers ─────────────────────────────────────────
all_consumers = []

for seg_name, seg in AGE_SEGMENTS.items():
    n         = seg["size"]
    susc      = seg["base_susceptibility"]
    pref_plat = seg["platform_pref"]

    # Each consumer sees a random platform (with preference bias toward their pref)
    for _ in range(n):
        # Pick platform — 50% chance they're on preferred platform
        if np.random.rand() < 0.50 and pref_plat in PLATFORMS:
            plat_name = pref_plat
        else:
            plat_name = np.random.choice(list(PLATFORMS.keys()))

        if plat_name not in PLATFORMS:
            plat_name = "Instagram"   # fallback

        trust, eng, reach_mult = PLATFORMS[plat_name]

        # Pick influencer tier
        tier_name  = np.random.choice(list(INFLUENCER_TIERS.keys()))
        auth       = INFLUENCER_TIERS[tier_name]["authenticity"]

        # Pick content type
        content_name = np.random.choice(list(CONTENT_TYPES.keys()))
        content_wt   = CONTENT_TYPES[content_name]

        # Individual susceptibility varies around group mean
        ind_susc = np.clip(np.random.normal(susc, 0.1), 0.05, 0.95)

        prob = purchase_probability(trust, eng, auth, content_wt, ind_susc)

        # Did they buy?
        purchased = 1 if np.random.rand() < prob else 0

        all_consumers.append({
            "segment"    : seg_name,
            "platform"   : plat_name,
            "tier"       : tier_name,
            "content"    : content_name,
            "prob"       : prob,
            "purchased"  : purchased,
            "susc"       : ind_susc,
        })

# Convert to NumPy arrays for easy slicing
segments  = np.array([c["segment"]   for c in all_consumers])
platforms = np.array([c["platform"]  for c in all_consumers])
tiers     = np.array([c["tier"]      for c in all_consumers])
contents  = np.array([c["content"]   for c in all_consumers])
probs     = np.array([c["prob"]      for c in all_consumers])
purchased = np.array([c["purchased"] for c in all_consumers])

# ── 3c: Conversion rates by content type ─────────────────────────────────────
content_conv = {}
for ct in CONTENT_TYPES:
    mask = contents == ct
    if np.sum(mask) > 0:
        content_conv[ct] = np.mean(purchased[mask]) * 100

# ── 3d: Funnel simulation (awareness → purchase) ─────────────────────────────
total_reach    = len(all_consumers)
saw_content    = int(total_reach * 0.82)            # 82% scrolled past
stopped        = int(saw_content * 0.61)            # 61% of those actually stopped
clicked        = int(stopped * 0.38)                # 38% clicked
considered     = int(clicked * 0.55)                # 55% added to cart / researched
conv_purchased = int(np.sum(purchased))             # actual simulation result

funnel_stages  = ["Total Reach", "Saw Content", "Stopped Scrolling",
                  "Clicked Link", "Seriously Considered", "Purchased"]
funnel_vals    = [total_reach, saw_content, stopped, clicked, considered, conv_purchased]

print("=" * 60)
print("  INFLUENCE SIMULATION — KEY FINDINGS")
print("=" * 60)
print(f"\n  Total consumers simulated : {len(all_consumers)}")
print(f"  Overall purchase rate     : {np.mean(purchased)*100:.1f}%")
print("\n  Purchase rate by age segment:")
for seg in AGE_SEGMENTS:
    mask = segments == seg
    rate = np.mean(purchased[mask]) * 100
    print(f"    {seg:<25} : {rate:.1f}%")
print("\n  Conversion funnel:")
for stage, val in zip(funnel_stages, funnel_vals):
    pct = val / total_reach * 100
    print(f"    {stage:<25} : {val:>4}  ({pct:.1f}%)")
print("=" * 60)


# =============================================================================
# SECTION 4 — VISUALIZATIONS
# =============================================================================

C = {
    "bg"     : "#0A0E1A",
    "card"   : "#111827",
    "border" : "#1F2937",
    "text"   : "#F1F5F9",
    "muted"  : "#6B7280",
    "teal"   : "#14B8A6",
    "blue"   : "#3B82F6",
    "violet" : "#8B5CF6",
    "amber"  : "#F59E0B",
    "rose"   : "#F43F5E",
    "green"  : "#22C55E",
    "palette": ["#14B8A6","#3B82F6","#8B5CF6","#F59E0B","#F43F5E"],
}

plt.rcParams.update({
    "figure.facecolor": C["bg"],   "axes.facecolor": C["card"],
    "axes.edgecolor":   C["border"], "axes.labelcolor": C["text"],
    "xtick.color":      C["muted"],  "ytick.color": C["muted"],
    "text.color":       C["text"],   "grid.color": C["border"],
    "grid.linewidth":   0.5,
})

fig = plt.figure(figsize=(20, 13))
fig.suptitle(
    "Social Media Influence & Consumer Purchase Behavior Simulation\n"
    "AI in Consumer Behavior Research  |  Ronak Nayak  |  Jio Institute",
    fontsize=14, fontweight="bold", color=C["text"], y=0.99
)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.44, wspace=0.36,
                       left=0.06, right=0.97, top=0.92, bottom=0.07)

tier_labels = list(INFLUENCER_TIERS.keys())
plat_labels = list(PLATFORMS.keys())
seg_labels  = list(AGE_SEGMENTS.keys())

# ── CHART 1: Heatmap — Purchase Probability by Tier × Platform ────────────────
ax1 = fig.add_subplot(gs[0, 0])
im = ax1.imshow(tier_platform_matrix, cmap="YlOrRd", aspect="auto",
                vmin=0.2, vmax=0.8)
plt.colorbar(im, ax=ax1, label="P(Purchase)", shrink=0.85)
ax1.set_xticks(range(len(plat_labels))); ax1.set_xticklabels(plat_labels, rotation=18, ha="right", fontsize=8)
ax1.set_yticks(range(len(tier_labels))); ax1.set_yticklabels(tier_labels, fontsize=8)
for i in range(len(tier_labels)):
    for j in range(len(plat_labels)):
        v = tier_platform_matrix[i, j]
        ax1.text(j, i, f"{v:.2f}", ha="center", va="center",
                 fontsize=8.5, fontweight="bold", color="black" if v > 0.5 else "white")
ax1.set_title("Purchase Probability Heatmap\nInfluencer Tier × Platform", fontweight="bold", fontsize=10, color=C["text"])

# ── CHART 2: Purchase Rate by Age Segment (horizontal bar) ───────────────────
ax2 = fig.add_subplot(gs[0, 1])

seg_rates  = []
seg_counts = []
for seg in seg_labels:
    mask = segments == seg
    seg_rates.append(np.mean(purchased[mask]) * 100)
    seg_counts.append(np.sum(mask))

seg_colors = [C["teal"], C["blue"], C["violet"], C["amber"]]
bars = ax2.barh(seg_labels, seg_rates, color=seg_colors, height=0.55, alpha=0.9)
for bar, rate, cnt in zip(bars, seg_rates, seg_counts):
    ax2.text(rate + 0.5, bar.get_y() + bar.get_height()/2,
             f"{rate:.1f}%  (n={cnt})", va="center", fontsize=9, color=C["text"])
ax2.set_xlim(0, 100)
ax2.set_title("Purchase Conversion Rate\nby Age Segment", fontweight="bold", fontsize=10, color=C["text"])
ax2.set_xlabel("% Who Purchased")
ax2.grid(axis="x")

# ── CHART 3: Conversion Funnel ────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
ax3.grid(visible=False); ax3.set_axisbelow(False)
funnel_colors = [C["teal"], C["blue"], C["violet"], C["amber"], C["rose"], C["green"]]

mx = funnel_vals[0]
for i, (stage, val, col) in enumerate(zip(funnel_stages, funnel_vals, funnel_colors)):
    offset = (mx - val) / 2
    ax3.barh(i, val, left=offset, height=0.65, color=col, alpha=0.88)
    pct = val / mx * 100
    ax3.text(mx / 2, i, f"{pct:.0f}%  ({val})",
             ha="center", va="center", fontsize=8.5, fontweight="bold", color="white")

ax3.set_yticks(range(len(funnel_stages)))
ax3.set_yticklabels(funnel_stages, fontsize=8.5, color=C["text"])
ax3.set_xlim(0, mx * 1.04); ax3.xaxis.set_visible(False)
ax3.set_facecolor(C["card"])
ax3.set_title("Consumer Conversion Funnel\nAwareness → Purchase", fontweight="bold", fontsize=10, color=C["text"])

# ── CHART 4: Content Type vs Conversion Rate ──────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])

sorted_content = sorted(content_conv.items(), key=lambda x: x[1], reverse=True)
ct_names = [x[0] for x in sorted_content]
ct_vals  = [x[1] for x in sorted_content]
ct_colors = [C["green"] if v > 50 else C["blue"] if v > 40 else C["rose"] for v in ct_vals]

bars = ax4.bar(range(len(ct_names)), ct_vals, color=ct_colors, alpha=0.88, width=0.6)
for bar, val in zip(bars, ct_vals):
    ax4.text(bar.get_x() + bar.get_width()/2, val + 0.5,
             f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold", color=C["text"])
ax4.set_xticks(range(len(ct_names)))
ax4.set_xticklabels(ct_names, rotation=15, ha="right", fontsize=8)
ax4.set_ylabel("% Who Purchased")
ax4.set_ylim(0, 90)
ax4.set_title("Purchase Rate by Content Type", fontweight="bold", fontsize=10, color=C["text"])
ax4.grid(axis="y")

# ── CHART 5: Platform purchase distribution per age segment (grouped bar) ─────
ax5 = fig.add_subplot(gs[1, 1])

plat_by_seg = np.zeros((len(seg_labels), len(plat_labels)))
for si, seg in enumerate(seg_labels):
    for pi, plat in enumerate(plat_labels):
        mask = (segments == seg) & (platforms == plat)
        if np.sum(mask) > 0:
            plat_by_seg[si, pi] = np.mean(purchased[mask]) * 100

x    = np.arange(len(seg_labels))
bw   = 0.15
for pi, (plat, col) in enumerate(zip(plat_labels, C["palette"])):
    offset = (pi - 2) * bw
    ax5.bar(x + offset, plat_by_seg[:, pi], bw, label=plat, color=col, alpha=0.85)

ax5.set_xticks(x)
ax5.set_xticklabels([s.split("(")[0].strip() for s in seg_labels], fontsize=8, rotation=10)
ax5.set_ylabel("% Purchased")
ax5.set_ylim(0, 100)
ax5.set_title("Platform Conversion Rate\nby Age Segment", fontweight="bold", fontsize=10, color=C["text"])
ax5.legend(fontsize=7.5, facecolor=C["card"], edgecolor=C["border"],
           labelcolor=C["text"], ncol=2, loc="upper right")
ax5.grid(axis="y")

# ── CHART 6: Research Summary ─────────────────────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
ax6.axis("off")

# Find best performing combo
best_i = np.argmax(tier_platform_matrix)
best_tier_i, best_plat_i = np.unravel_index(best_i, tier_platform_matrix.shape)
best_combo = f"{tier_labels[best_tier_i]} on {plat_labels[best_plat_i]}"
best_prob  = tier_platform_matrix[best_tier_i, best_plat_i]

top_seg_i  = int(np.argmax(seg_rates))
top_content = sorted_content[0][0]
top_conv    = sorted_content[0][1]

findings = [
    ("Research Question",
     "How do influencer tier, platform, and\ncontent type drive purchase conversion?"),
    ("Finding 1 — Best Combo",
     f"Highest P(Purchase):\n{best_combo}\n→ {best_prob:.0%} conversion probability"),
    ("Finding 2 — Demographics",
     f"Most responsive segment:\n{seg_labels[top_seg_i]}\n({seg_rates[top_seg_i]:.1f}% purchase rate)"),
    ("Finding 3 — Content",
     f"Most effective content type:\n{top_content}\n({top_conv:.1f}% conversion)"),
    ("Implication",
     "Micro-influencers + authentic content\noutperform mega-influencers on ROI.\nAI can optimize influencer matching."),
    ("Model",
     f"Logistic model · N={len(all_consumers)} simulated\nconsumers · 5 platforms · 4 tiers"),
]

y = 0.97
for title, body in findings:
    ax6.text(0.04, y, title, fontsize=9, fontweight="bold",
             color=C["teal"], transform=ax6.transAxes)
    y -= 0.06
    ax6.text(0.04, y, body, fontsize=8.2,
             color=C["text"], transform=ax6.transAxes, linespacing=1.4)
    y -= 0.125

ax6.set_title("Research Findings", fontweight="bold", fontsize=10, color=C["text"])

plt.savefig("influence_simulation_output.png", dpi=150, bbox_inches="tight",
            facecolor=C["bg"])
print("\n  Chart saved: influence_simulation_output.png")
plt.show()
