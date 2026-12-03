# E-Commerce Customer Churn — Blended Design System

> **Editorial Analytics Lab**: Combining Seline Analytics' warm-paper clarity, Hume AI's scientific pastel restraint, and Index's technical blueprint precision.

---

## 1. Design Philosophy & Source Mapping

| Dimension | Adopted From | Applied Role in Dashboard |
|---|---|---|
| **Canvas & Card Elevation** | **Seline Analytics** (`#fafaf9` canvas, `#ffffff` flat cards, `1px #e8e6e5` hairline borders, subtle `0 4px 16px rgba(0,0,0,0.04)` lift) | Warm paper page background with crisp white KPI cards, chart frames, and form containers. |
| **Warm Secondary Surface & Pastel Washes** | **Hume AI** (`#fff9f3` Bone, `#c094e4` Iris, `#daf7ee` Mint, `#fce0ee` Blush, `#ffe9cf` Meringue) | Warm Bone sidebar, Iris violet data bars, and soft pastel washes for info/success/warning/error callouts. |
| **Chromatic Action & Highlight Span** | **Seline Analytics** (`#3ba6f1` Cyan Signal, `#3398e1` Cyan Edge, `#c1e1f7` Sky Wash) | Inline Sky Wash highlight in the hero title, focus rings, and binary chart contrast alongside Iris. |
| **Technical Micro-Labels & Dashed Dividers** | **Index** + **Hume AI** (`JetBrains Mono` uppercase `+0.06em` tracking, `1px dashed` dividers & eyebrow chips, `tabular-nums`) | Eyebrow pill badge, uppercase KPI/metric labels, tabular numerical alignment, and blueprint-style dashed section dividers. |
| **Pill Geometry** | **Hume AI** + **Seline Analytics** + **Index** (`9999px` radius) | Active tab pills (`#1c1917` Soot fill with white text), primary submit CTA button, and status eyebrow chips. |

---

## 2. Color Tokens

| Token | Hex | Usage |
|---|---|---|
| `--bg-canvas` | `#fafaf9` | Main page background (Seline Stone Canvas) |
| `--bg-sidebar` | `#fff9f3` | Sidebar & warm section wash (Hume Bone) |
| `--bg-card` | `#ffffff` | KPI cards, metric tiles, plot containers, form panel |
| `--border-hairline` | `#e8e6e5` | Primary structural 1px solid borders (Seline Stone Border) |
| `--border-dashed` | `#d6d3d1` | Blueprint-style 1px dashed section dividers (Index × Seline) |
| `--text-primary` | `#1c1917` | Headings, metric values, active tab fill (Seline Soot / Hume Ink) |
| `--text-secondary` | `#78716c` | Body descriptions, axis ticks, helper captions (Seline Warm Gray) |
| `--accent-cyan` | `#3ba6f1` | Primary signal accent & Retained (`0`) series (Seline Cyan Signal) |
| `--accent-sky-wash` | `#c1e1f7` | Inline title highlight wash (Seline Sky Wash) |
| `--accent-iris` | `#c094e4` | Feature Importance bars & Churned (`1`) series (Hume Iris) |
| `--accent-periwinkle` | `#7089ba` | Technical annotations, correlation & confusion matrix tones (Index Periwinkle) |
| `--wash-mint` | `#daf7ee` | Low-risk / success callout surface (Hume Mint) |
| `--wash-blush` | `#fce0ee` | High-risk / churn alert surface (Hume Blush) |
| `--wash-meringue` | `#ffe9cf` | Data leakage / warning callout surface (Hume Meringue) |

---

## 3. Typography

- **Primary Sans (`Inter`):** Clean, legible analytics UI copy (`14px–15px`, line-height `1.6`) and tight-tracked headings (`-0.025em`, weights `500–600`, avoiding heavy shouty weights).
- **Lab-Label Monospace (`JetBrains Mono`):** Uppercase `11px` labels with `+0.06em` letter spacing for KPI labels, eyebrow badges, and tab/section annotations; `tabular-nums` enabled on all metrics.

---

## 4. Data Visualization Guidelines (Matplotlib / Seaborn)

- **Canvas:** Pure white (`#ffffff`) plot background framed inside subtle card styling; top and right spines removed (`despine`), left/bottom spines in `#d6d3d1`.
- **Gridlines:** Subtle horizontal/vertical dashed gridlines in `#e8e6e5` (`alpha=0.8`).
- **Palettes:**
  - Binary Target (`Churn = 0` vs `1`): `#3ba6f1` (Cyan Signal) vs `#c094e4` (Iris Violet).
  - Ranked Feature Importance Bars: `#c094e4` (Hume Iris) single-hue horizontal bars.
  - Correlation Heatmap: Custom diverging palette (`#7089ba` Periwinkle → `#fafaf9` Stone → `#c094e4` Iris).
  - Confusion Matrix: Custom sequential palette (`#fafaf9` → `#c1e1f7` → `#7089ba` → `#1c1917`).
