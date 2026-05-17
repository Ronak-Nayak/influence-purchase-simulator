# Project 2: Social Media Influence & Consumer Purchase Pattern Simulator

## Research Question
**"How do influencer follower count, engagement rate, platform trust, and
content type combine to drive purchase conversion across consumer segments?"**

This project models the core mechanics of influencer marketing — a rapidly
growing field where AI is being used to match brands with optimal creators.

## What This Project Does
- Defines 4 influencer tiers (Mega/Macro/Mid/Micro) across 5 platforms
- Models purchase probability using a manually-implemented weighted logistic function
- Simulates 480 individual consumers across 4 age segments (Gen Z → Boomers)
- Generates a consumer conversion funnel (Awareness → Purchase)
- Compares which content types and platform-tier combinations convert best

## Key Findings
| Influencer Tier | Authenticity | Best Platform | Approx. P(Purchase) |
|-----------------|-------------|---------------|---------------------|
| Micro (1K–10K)  | 0.88 (high) | LinkedIn/YT   | ~0.65+              |
| Mid (10K–100K)  | 0.78        | YouTube       | ~0.58               |
| Macro (100K–1M) | 0.65        | Instagram     | ~0.50               |
| Mega (>1M)      | 0.50 (low)  | TikTok        | ~0.42               |

**Insight**: Micro-influencers outperform mega-influencers on purchase conversion
because higher authenticity compensates for lower reach — a finding with major
implications for AI-powered influencer recommendation systems.

## The Model (Logistic Function)
```
P(purchase) = sigmoid( 0.30·trust + 0.25·engagement + 0.20·authenticity
                      + 0.15·content_weight + 0.10·susceptibility - 0.55 )
```
Every weight is interpretable and explainable — no black box.

## Libraries Used
- `numpy` — simulation, probability calculations, matrix operations
- `matplotlib` — heatmap, horizontal bar, funnel, grouped bar, summary panel (6 charts)

## How to Run
```bash
python influence_simulator.py
```
Output: `influence_simulation_output.png`

## Academic Relevance
Directly models the research themes in Dr. Prasad's work:
- AI optimization of influencer-consumer matching
- Platform-specific trust and engagement dynamics
- Age-segment behavioral differences in digital ecosystems
- Content-type effectiveness for purchase conversion
