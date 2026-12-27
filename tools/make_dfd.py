"""Generate the CiteRAG Level-1 Data Flow Diagram (DFD).

Standard symbols: external entity = double-bordered rectangle,
process = rounded rectangle, data store = open-ended rectangle,
data flow = labelled arrow. Output: screenshots/06-dfd.png (~2000px wide).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent.parent / "screenshots" / "06-dfd.png"

INK = "#111827"
ACCENT = "#3730a3"
PROC_FILL = "#eef2ff"
STORE_FILL = "#ecfdf5"
ENTITY_FILL = "#fff7ed"

fig, ax = plt.subplots(figsize=(20, 13.6), dpi=100)
ax.set_xlim(0, 200)
ax.set_ylim(0, 140)
ax.axis("off")
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

ax.text(100, 136.5, "CiteRAG — Data Flow Diagram (Level 1)",
        ha="center", va="center", fontsize=25, fontweight="bold", color=INK)
ax.text(100, 132.3,
        "Hybrid PDF & codebase Q&A with exact, verifier-checked citations",
        ha="center", va="center", fontsize=14.5, color="#4b5563")


def entity(x, y, w, h, label):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=ENTITY_FILL,
                           edgecolor=INK, linewidth=2))
    ax.add_patch(Rectangle((x + 1.1, y + 1.1), w - 2.2, h - 2.2,
                           facecolor="none", edgecolor=INK, linewidth=1.1))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=16, fontweight="bold", color=INK)


def process(x, y, w, h, number, label):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=2.2",
        facecolor=PROC_FILL, edgecolor=ACCENT, linewidth=2.1))
    ax.plot([x + 1.5, x + w - 1.5], [y + h - 5.2, y + h - 5.2],
            color=ACCENT, linewidth=1.1)
    ax.text(x + w / 2, y + h - 2.6, number, ha="center", va="center",
            fontsize=13, fontweight="bold", color=ACCENT)
    ax.text(x + w / 2, y + (h - 5.2) / 2, label, ha="center", va="center",
            fontsize=14.5, fontweight="bold", color=INK, linespacing=1.35)


def store(x, y, w, h, code, label):
    # Open-ended rectangle: top/bottom lines + double line at the left.
    ax.add_patch(Rectangle((x, y), w, h, facecolor=STORE_FILL,
                           edgecolor="none"))
    ax.plot([x, x + w], [y + h, y + h], color=INK, linewidth=2)
    ax.plot([x, x + w], [y, y], color=INK, linewidth=2)
    ax.plot([x, x], [y, y + h], color=INK, linewidth=2)
    ax.plot([x + 7, x + 7], [y, y + h], color=INK, linewidth=1.4)
    ax.plot([x + w, x + w], [y, y + h], color=INK, linewidth=2)
    ax.text(x + 3.5, y + h / 2, code, ha="center", va="center",
            fontsize=13, fontweight="bold", color=INK)
    ax.text(x + 7 + (w - 7) / 2, y + h / 2, label, ha="center", va="center",
            fontsize=13.5, fontweight="bold", color=INK)


def flow(start, end, label, label_xy, rad=0.0, ha="center"):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=21,
        linewidth=1.9, color=INK, shrinkA=1, shrinkB=1,
        connectionstyle=f"arc3,rad={rad}"))
    ax.text(label_xy[0], label_xy[1], label, ha=ha, va="center",
            fontsize=11.8, color=INK, linespacing=1.3,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.6))


# --- External entity -------------------------------------------------------
entity(4, 60, 22, 24, "User")

# --- Processes -------------------------------------------------------------
process(40, 106, 31, 20, "1.0", "Ingest\nSource")
process(85, 106, 31, 20, "2.0", "Chunk &\nEmbed")
process(85, 38, 31, 20, "3.0", "Hybrid\nRetrieval")
process(85, 12, 31, 20, "4.0", "Grounded\nGeneration")
process(40, 12, 31, 20, "5.0", "Citation\nVerification")

# --- Data stores -----------------------------------------------------------
store(132, 114, 46, 13, "D4", "Source Files")
store(132, 97, 46, 13, "D1", "SQLite Metadata")
store(132, 80, 46, 13, "D2", "Qdrant Vectors")
store(132, 63, 46, 13, "D3", "BM25 Index")

# --- Ingestion flows -------------------------------------------------------
flow((26, 82), (42, 106), "PDF / ZIP /\nGitHub URL", (29, 99), rad=-0.12)
flow((71, 116), (85, 116), "extracted text\n& code files", (78, 121.5))
flow((116, 123), (132, 122), "original files", (124, 126.5))
flow((116, 113), (132, 106), "chunks +\nmetadata", (124, 112.5))
flow((116, 108), (132, 89), "embeddings", (122, 94), rad=0.08)
flow((112, 106), (132, 72), "tokenized\nchunks", (116, 84), rad=0.10)

# --- Query flows -----------------------------------------------------------
flow((26, 64), (85, 47), "question +\nselected sources", (52, 60), rad=0.10)
flow((140, 80), (116, 54), "dense candidates\n(cosine search)", (146, 57), rad=-0.12)
flow((132, 66), (116, 45), "BM25 candidates\n(keyword search)", (137, 51), rad=-0.10)
flow((100, 38), (100, 32), "evidence chunks\nE1..En", (113, 35), ha="left")
flow((85, 22), (71, 22), "LLM JSON:\nevidence_id + quote", (78, 35.5))

# D1 -> 5.0: verifier resolves coordinates from SQLite metadata.
flow((132, 101), (62, 32), "stored page / line\ncoordinates", (93, 71), rad=0.18)

flow((44, 32), (16, 60), "verified claims with resolved\npage / line coordinates",
     (24, 42), rad=0.12)

# --- Legend ----------------------------------------------------------------
lx, ly = 132, 12
ax.text(lx, ly + 19, "Legend", fontsize=13, fontweight="bold", color=INK)
ax.add_patch(Rectangle((lx, ly + 13.5), 7, 4.2, facecolor=ENTITY_FILL,
                       edgecolor=INK, linewidth=1.6))
ax.add_patch(Rectangle((lx + 0.7, ly + 14.2), 5.6, 2.8, facecolor="none",
                       edgecolor=INK, linewidth=0.9))
ax.text(lx + 9, ly + 15.6, "External entity", fontsize=11.5, va="center")
ax.add_patch(FancyBboxPatch((lx, ly + 7.5), 7, 4.2,
                            boxstyle="round,pad=0,rounding_size=1",
                            facecolor=PROC_FILL, edgecolor=ACCENT, linewidth=1.6))
ax.text(lx + 9, ly + 9.6, "Process", fontsize=11.5, va="center")
ax.plot([lx, lx + 7], [ly + 5.7, ly + 5.7], color=INK, linewidth=1.6)
ax.plot([lx, lx + 7], [ly + 1.5, ly + 1.5], color=INK, linewidth=1.6)
ax.plot([lx, lx], [ly + 1.5, ly + 5.7], color=INK, linewidth=1.6)
ax.plot([lx + 2, lx + 2], [ly + 1.5, ly + 5.7], color=INK, linewidth=1.1)
ax.text(lx + 9, ly + 3.6, "Data store", fontsize=11.5, va="center")

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
fig.savefig(OUT, facecolor="white")
print(f"wrote {OUT}")
