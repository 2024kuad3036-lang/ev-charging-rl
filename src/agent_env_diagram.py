import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.size"] = 9
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.set_xlim(0, 12)
ax.set_ylim(0, 5.4)
ax.axis("off")


def box(x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.04,rounding_size=0.15",
                                fc=color, ec="black", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=12, lw=1.3, color="black"))


# Agent
box(0.2, 1.6, 3.6, 2.4,
    "AGENT\n\nQ-learning, SARSA or\nMonte-Carlo control\n"
    r"$\epsilon$-greedy policy" "\nQ-table with 384 states\nand 3 actions",
    "#dbeafe")
ax.text(2.0, 1.05, r"Reward $r=-c_t-\lambda\,u_t+\beta\,e_t$", ha="center", fontsize=8.5)
ax.text(2.0, 0.6, "$c_t$: electricity cost, $u_t$: unmet kWh,", ha="center", fontsize=7.5)
ax.text(2.0, 0.25, "$e_t$: delivered kWh", ha="center", fontsize=7.5)

# Environment
ax.add_patch(FancyBboxPatch((7.3, 0.2), 4.5, 5.0,
                            boxstyle="round,pad=0.04,rounding_size=0.15",
                            fc="#f3f4f6", ec="black", lw=1))
ax.text(9.55, 4.9, "ENVIRONMENT", ha="center", fontweight="bold", fontsize=9)
ax.text(9.55, 4.55, "EV charging station", ha="center", fontsize=8.5)
box(7.5, 3.3, 4.1, 1.0, "ACN-Data sessions:\narrival, departure,\nenergy needed", "#fef3c7")
box(7.5, 1.95, 4.1, 1.15, "Station: capacity $P_{max}$,\n6.6 kW per car, earliest-\ndeparture-first sharing", "#dcfce7")
box(7.5, 0.5, 4.1, 1.2, "Time-of-use tariff price(hour)\n1 day = 48 steps of 30 min", "#fce7f3")

# Interaction arrows
arrow(3.95, 3.3, 7.15, 3.3)
ax.text(5.55, 3.75, "Action $a_t$:\n0, 50 or 100 % of $P_{max}$", ha="center", fontsize=8.5)
arrow(7.15, 2.2, 3.95, 2.2)
ax.text(5.55, 1.55, "State $s_{t+1}$,\nreward $r_{t+1}$", ha="center", fontsize=8.5)

plt.savefig("results/agent_env_diagram.png", dpi=500, bbox_inches="tight")