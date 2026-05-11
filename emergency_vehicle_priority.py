"""
Emergency Vehicle Priority System
==================================
A simulation of traffic signal priority for emergency vehicles
using real-world-style datasets, graph-based routing, and
data visualization.

Libraries: pandas, matplotlib, numpy, networkx
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import networkx as nx
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ─────────────────────────────────────────────
# 1. DATASET GENERATION
# ─────────────────────────────────────────────

def generate_traffic_dataset(n_intersections=12, n_records=500):
    """Generate a simulated city traffic dataset."""
    intersection_ids = [f"INT_{i:02d}" for i in range(1, n_intersections + 1)]

    data = {
        "timestamp": pd.date_range("2024-01-15 07:00", periods=n_records, freq="2min"),
        "intersection_id": np.random.choice(intersection_ids, n_records),
        "vehicle_count": np.random.randint(5, 80, n_records),
        "avg_speed_kmph": np.round(np.random.normal(35, 12, n_records).clip(5, 70), 1),
        "signal_phase": np.random.choice(["GREEN", "RED", "YELLOW"], n_records, p=[0.5, 0.4, 0.1]),
        "congestion_level": np.random.choice(["LOW", "MEDIUM", "HIGH"], n_records, p=[0.4, 0.35, 0.25]),
        "road_type": np.random.choice(["MAIN", "SECONDARY", "ARTERIAL"], n_records, p=[0.4, 0.35, 0.25]),
        "time_of_day": np.random.choice(["MORNING_PEAK", "MIDDAY", "EVENING_PEAK", "NIGHT"], n_records),
    }

    df = pd.DataFrame(data)
    df["congestion_score"] = df["congestion_level"].map({"LOW": 1, "MEDIUM": 2, "HIGH": 3})
    df["delay_seconds"] = (df["congestion_score"] * 15 +
                           np.random.randint(0, 30, n_records)).clip(0, 120)
    return df


def generate_emergency_vehicle_data(n_vehicles=8):
    """Generate simulated emergency vehicle dispatch events."""
    vehicle_types = ["AMBULANCE", "FIRE_TRUCK", "POLICE"]
    priorities    = {"AMBULANCE": 1, "FIRE_TRUCK": 2, "POLICE": 3}

    vehicles = []
    for i in range(n_vehicles):
        v_type = np.random.choice(vehicle_types, p=[0.5, 0.3, 0.2])
        start  = f"INT_{np.random.randint(1, 13):02d}"
        end    = f"INT_{np.random.randint(1, 13):02d}"
        while end == start:
            end = f"INT_{np.random.randint(1, 13):02d}"

        vehicles.append({
            "vehicle_id":      f"EV_{i+1:03d}",
            "vehicle_type":    v_type,
            "priority_level":  priorities[v_type],
            "dispatch_time":   pd.Timestamp("2024-01-15") + pd.Timedelta(hours=np.random.randint(7, 22)),
            "origin":          start,
            "destination":     end,
            "estimated_speed": np.random.randint(60, 100),
            "status":          np.random.choice(["DISPATCHED", "EN_ROUTE", "ARRIVED"], p=[0.3, 0.5, 0.2]),
        })

    return pd.DataFrame(vehicles)


# ─────────────────────────────────────────────
# 2. CITY ROAD NETWORK (NetworkX Graph)
# ─────────────────────────────────────────────

def build_city_graph(n_intersections=12):
    """Build a weighted directed graph representing city intersections."""
    G = nx.DiGraph()

    # Fixed 2-D positions for a realistic city grid feel
    positions = {
        "INT_01": (0, 4),  "INT_02": (2, 4),  "INT_03": (4, 4),
        "INT_04": (0, 2),  "INT_05": (2, 2),  "INT_06": (4, 2),
        "INT_07": (6, 4),  "INT_08": (6, 2),  "INT_09": (2, 0),
        "INT_10": (4, 0),  "INT_11": (6, 0),  "INT_12": (0, 0),
    }

    G.add_nodes_from(positions.keys())
    nx.set_node_attributes(G, positions, "pos")

    # Road edges with base travel time (seconds)
    edges = [
        ("INT_01", "INT_02", 45), ("INT_02", "INT_01", 45),
        ("INT_02", "INT_03", 60), ("INT_03", "INT_02", 60),
        ("INT_03", "INT_07", 50), ("INT_07", "INT_03", 50),
        ("INT_01", "INT_04", 55), ("INT_04", "INT_01", 55),
        ("INT_02", "INT_05", 40), ("INT_05", "INT_02", 40),
        ("INT_03", "INT_06", 45), ("INT_06", "INT_03", 45),
        ("INT_04", "INT_05", 50), ("INT_05", "INT_04", 50),
        ("INT_05", "INT_06", 55), ("INT_06", "INT_05", 55),
        ("INT_06", "INT_08", 40), ("INT_08", "INT_06", 40),
        ("INT_07", "INT_08", 60), ("INT_08", "INT_07", 60),
        ("INT_04", "INT_12", 70), ("INT_12", "INT_04", 70),
        ("INT_09", "INT_05", 65), ("INT_05", "INT_09", 65),
        ("INT_09", "INT_10", 50), ("INT_10", "INT_09", 50),
        ("INT_10", "INT_06", 55), ("INT_06", "INT_10", 55),
        ("INT_10", "INT_11", 45), ("INT_11", "INT_10", 45),
        ("INT_11", "INT_08", 60), ("INT_08", "INT_11", 60),
        ("INT_12", "INT_09", 80), ("INT_09", "INT_12", 80),
    ]

    for u, v, t in edges:
        G.add_edge(u, v, weight=t, base_time=t)

    return G


def apply_traffic_to_graph(G, traffic_df):
    """Update edge weights based on current congestion levels."""
    # Compute per-intersection congestion score
    congestion = (traffic_df.groupby("intersection_id")["congestion_score"]
                            .mean()
                            .to_dict())

    multipliers = {1: 1.0, 2: 1.5, 3: 2.2}  # LOW / MEDIUM / HIGH

    for u, v, data in G.edges(data=True):
        score = congestion.get(u, 1.5)  # default medium
        bucket = min(int(score) + 1, 3)
        G[u][v]["weight"]      = data["base_time"] * multipliers[bucket]
        G[u][v]["congestion"]  = score

    return G


# ─────────────────────────────────────────────
# 3. PRIORITY ROUTING ENGINE
# ─────────────────────────────────────────────

def find_priority_route(G, origin, destination, vehicle_type):
    """
    Find the optimal route for an emergency vehicle.
    - Priority vehicles use a reduced weight graph (signal pre-emption).
    - Returns path, normal time, priority time, time saved.
    """
    # Normal route
    try:
        normal_path = nx.dijkstra_path(G, origin, destination, weight="weight")
        normal_time = nx.dijkstra_path_length(G, origin, destination, weight="weight")
    except nx.NetworkXNoPath:
        return None, None, None, None

    # Priority graph: reduce all edge weights (green wave simulation)
    reduction = {"AMBULANCE": 0.45, "FIRE_TRUCK": 0.50, "POLICE": 0.60}
    factor = reduction.get(vehicle_type, 0.55)

    G_priority = G.copy()
    for u, v in G_priority.edges():
        G_priority[u][v]["weight"] *= factor

    priority_path = nx.dijkstra_path(G_priority, origin, destination, weight="weight")
    priority_time = nx.dijkstra_path_length(G, origin, destination, weight="weight") * factor

    time_saved = normal_time - priority_time
    return priority_path, normal_time, priority_time, time_saved


def compute_all_routes(G, ev_df):
    """Compute priority routes for all emergency vehicles."""
    results = []
    for _, row in ev_df.iterrows():
        path, n_time, p_time, saved = find_priority_route(
            G, row["origin"], row["destination"], row["vehicle_type"]
        )
        results.append({
            "vehicle_id":      row["vehicle_id"],
            "vehicle_type":    row["vehicle_type"],
            "priority_level":  row["priority_level"],
            "origin":          row["origin"],
            "destination":     row["destination"],
            "path":            path,
            "path_length":     len(path) if path else 0,
            "normal_time_s":   round(n_time, 1) if n_time else None,
            "priority_time_s": round(p_time, 1) if p_time else None,
            "time_saved_s":    round(saved, 1) if saved else None,
            "efficiency_pct":  round((saved / n_time) * 100, 1) if saved else None,
        })
    return pd.DataFrame(results)


# ─────────────────────────────────────────────
# 4. SIGNAL PRIORITY LOGIC
# ─────────────────────────────────────────────

def compute_signal_priority(traffic_df, routes_df):
    """
    Determine which intersections need signal pre-emption.
    Returns a DataFrame with current phase and recommended action.
    """
    # Latest signal state per intersection
    latest = (traffic_df.sort_values("timestamp")
                        .groupby("intersection_id")
                        .last()
                        .reset_index()[["intersection_id", "signal_phase",
                                       "congestion_level", "vehicle_count"]])

    # Intersections on any active emergency route
    active_nodes = set()
    for _, row in routes_df.dropna(subset=["path"]).iterrows():
        if row["path"]:
            active_nodes.update(row["path"])

    latest["on_emergency_route"] = latest["intersection_id"].isin(active_nodes)
    latest["recommended_action"] = latest.apply(
        lambda r: "FORCE GREEN" if r["on_emergency_route"] else
                  ("HOLD" if r["signal_phase"] == "GREEN" else "NORMAL"),
        axis=1
    )
    latest["priority_vehicles"] = latest["intersection_id"].apply(
        lambda x: sum(1 for _, r in routes_df.iterrows()
                      if r["path"] and x in r["path"])
    )
    return latest


# ─────────────────────────────────────────────
# 5. ANALYTICS
# ─────────────────────────────────────────────

def compute_analytics(traffic_df, ev_df, routes_df):
    """Compute key performance metrics."""
    stats = {
        "total_intersections":      traffic_df["intersection_id"].nunique(),
        "total_records":            len(traffic_df),
        "avg_congestion_score":     round(traffic_df["congestion_score"].mean(), 2),
        "peak_vehicle_count":       traffic_df["vehicle_count"].max(),
        "high_congestion_pct":      round((traffic_df["congestion_level"] == "HIGH").mean() * 100, 1),
        "total_emergency_vehicles": len(ev_df),
        "ambulances":               (ev_df["vehicle_type"] == "AMBULANCE").sum(),
        "fire_trucks":              (ev_df["vehicle_type"] == "FIRE_TRUCK").sum(),
        "police":                   (ev_df["vehicle_type"] == "POLICE").sum(),
        "avg_time_saved_s":         round(routes_df["time_saved_s"].mean(), 1),
        "total_time_saved_s":       round(routes_df["time_saved_s"].sum(), 1),
        "avg_efficiency_pct":       round(routes_df["efficiency_pct"].mean(), 1),
        "max_efficiency_pct":       round(routes_df["efficiency_pct"].max(), 1),
    }
    return stats


# ─────────────────────────────────────────────
# 6. VISUALIZATION
# ─────────────────────────────────────────────

COLORS = {
    "bg":        "#0d1117",
    "panel":     "#161b22",
    "border":    "#30363d",
    "red":       "#ff4545",
    "orange":    "#ff8c00",
    "green":     "#3fb950",
    "blue":      "#58a6ff",
    "purple":    "#bc8cff",
    "yellow":    "#e3b341",
    "text":      "#e6edf3",
    "subtext":   "#8b949e",
    "AMBULANCE": "#ff4545",
    "FIRE_TRUCK":"#ff8c00",
    "POLICE":    "#58a6ff",
}


def plot_city_network(ax, G, routes_df, signals_df):
    """Draw city road network with emergency routes highlighted."""
    pos = nx.get_node_attributes(G, "pos")
    ax.set_facecolor(COLORS["bg"])

    # Congestion colour on edges
    congestion_vals = [G[u][v].get("congestion", 1.5) for u, v in G.edges()]
    norm = Normalize(vmin=1, vmax=3)
    cmap = plt.cm.RdYlGn_r

    edge_colors = [cmap(norm(v)) for v in congestion_vals]
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=edge_colors,
                           width=2, alpha=0.5, arrows=False)

    # Draw each emergency route
    route_colors = [COLORS[t] for t in routes_df["vehicle_type"].unique()]
    plotted = {}
    for _, row in routes_df.dropna(subset=["path"]).iterrows():
        if not row["path"] or len(row["path"]) < 2:
            continue
        path_edges = list(zip(row["path"][:-1], row["path"][1:]))
        col = COLORS[row["vehicle_type"]]
        nx.draw_networkx_edges(G, pos, edgelist=path_edges, ax=ax,
                               edge_color=col, width=4, alpha=0.85,
                               arrows=True, arrowsize=18,
                               connectionstyle="arc3,rad=0.08")
        plotted[row["vehicle_type"]] = col

    # Nodes – colour by signal action
    action_color = {"FORCE GREEN": COLORS["green"],
                    "HOLD":        COLORS["yellow"],
                    "NORMAL":      COLORS["subtext"]}
    node_colors = []
    for node in G.nodes():
        row = signals_df[signals_df["intersection_id"] == node]
        if not row.empty:
            action = row.iloc[0]["recommended_action"]
            node_colors.append(action_color.get(action, COLORS["subtext"]))
        else:
            node_colors.append(COLORS["subtext"])

    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=500, alpha=0.95)
    nx.draw_networkx_labels(G, pos, ax=ax,
                            font_color=COLORS["text"], font_size=7,
                            font_weight="bold")

    # Legend
    legend_items = [
        mpatches.Patch(color=COLORS["green"],   label="Signal: FORCE GREEN"),
        mpatches.Patch(color=COLORS["yellow"],  label="Signal: HOLD"),
        mpatches.Patch(color=COLORS["subtext"], label="Signal: NORMAL"),
        mpatches.Patch(color=COLORS["red"],     label="Ambulance Route"),
        mpatches.Patch(color=COLORS["orange"],  label="Fire Truck Route"),
        mpatches.Patch(color=COLORS["blue"],    label="Police Route"),
    ]
    ax.legend(handles=legend_items, loc="lower left", fontsize=7,
              facecolor=COLORS["panel"], edgecolor=COLORS["border"],
              labelcolor=COLORS["text"])

    ax.set_title("City Road Network — Emergency Vehicle Routes", color=COLORS["text"],
                 fontsize=12, fontweight="bold", pad=10)
    ax.axis("off")


def plot_congestion_heatmap(ax, traffic_df):
    """Bar chart of average congestion per intersection."""
    avg = (traffic_df.groupby("intersection_id")["congestion_score"]
                     .mean()
                     .sort_values(ascending=False))

    colors = [COLORS["red"] if v > 2.2 else
              COLORS["orange"] if v > 1.5 else
              COLORS["green"] for v in avg.values]

    bars = ax.bar(avg.index, avg.values, color=colors, edgecolor=COLORS["border"], width=0.6)
    ax.axhline(2.0, color=COLORS["yellow"], linewidth=1.5, linestyle="--", label="Threshold")
    ax.set_facecolor(COLORS["panel"])
    ax.set_title("Average Congestion Score per Intersection", color=COLORS["text"],
                 fontsize=10, fontweight="bold")
    ax.set_xlabel("Intersection", color=COLORS["subtext"], fontsize=8)
    ax.set_ylabel("Congestion Score (1-3)", color=COLORS["subtext"], fontsize=8)
    ax.tick_params(colors=COLORS["subtext"], labelsize=7, rotation=45)
    ax.legend(fontsize=8, facecolor=COLORS["bg"], edgecolor=COLORS["border"],
              labelcolor=COLORS["text"])
    for spine in ax.spines.values():
        spine.set_edgecolor(COLORS["border"])


def plot_time_saved(ax, routes_df):
    """Horizontal bar chart of time saved per emergency vehicle."""
    df = routes_df.dropna(subset=["time_saved_s"]).sort_values("time_saved_s", ascending=True)
    colors = [COLORS[t] for t in df["vehicle_type"]]

    bars = ax.barh(df["vehicle_id"], df["time_saved_s"], color=colors,
                   edgecolor=COLORS["border"], height=0.6)

    # Annotate
    for bar, pct in zip(bars, df["efficiency_pct"]):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                f"{pct:.0f}%", va="center", ha="left",
                color=COLORS["text"], fontsize=7)

    ax.set_facecolor(COLORS["panel"])
    ax.set_title("Time Saved per Emergency Vehicle (seconds)", color=COLORS["text"],
                 fontsize=10, fontweight="bold")
    ax.set_xlabel("Time Saved (s)", color=COLORS["subtext"], fontsize=8)
    ax.tick_params(colors=COLORS["subtext"], labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(COLORS["border"])

    legend_items = [
        mpatches.Patch(color=COLORS["AMBULANCE"],  label="Ambulance"),
        mpatches.Patch(color=COLORS["FIRE_TRUCK"], label="Fire Truck"),
        mpatches.Patch(color=COLORS["POLICE"],     label="Police"),
    ]
    ax.legend(handles=legend_items, fontsize=7, facecolor=COLORS["bg"],
              edgecolor=COLORS["border"], labelcolor=COLORS["text"])


def plot_traffic_trend(ax, traffic_df):
    """Line chart of vehicle count over time."""
    ts = (traffic_df.set_index("timestamp")
                    .resample("15min")["vehicle_count"]
                    .mean()
                    .dropna())

    ax.fill_between(ts.index, ts.values, alpha=0.25, color=COLORS["blue"])
    ax.plot(ts.index, ts.values, color=COLORS["blue"], linewidth=2)

    # Mark peaks
    peak_idx = ts.idxmax()
    ax.axvline(peak_idx, color=COLORS["red"], linewidth=1.5, linestyle="--", label="Peak")

    ax.set_facecolor(COLORS["panel"])
    ax.set_title("Traffic Volume Trend (15-min avg)", color=COLORS["text"],
                 fontsize=10, fontweight="bold")
    ax.set_xlabel("Time", color=COLORS["subtext"], fontsize=8)
    ax.set_ylabel("Avg Vehicle Count", color=COLORS["subtext"], fontsize=8)
    ax.tick_params(colors=COLORS["subtext"], labelsize=7)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)
    ax.legend(fontsize=8, facecolor=COLORS["bg"], edgecolor=COLORS["border"],
              labelcolor=COLORS["text"])
    for spine in ax.spines.values():
        spine.set_edgecolor(COLORS["border"])


def plot_vehicle_type_dist(ax, ev_df):
    """Donut chart of emergency vehicle types."""
    counts = ev_df["vehicle_type"].value_counts()
    colors = [COLORS.get(t, COLORS["blue"]) for t in counts.index]

    wedges, texts, autotexts = ax.pie(
        counts.values, labels=counts.index,
        colors=colors, autopct="%1.0f%%",
        startangle=90, pctdistance=0.75,
        wedgeprops=dict(width=0.55, edgecolor=COLORS["bg"], linewidth=3)
    )
    for t in texts:
        t.set_color(COLORS["text"]); t.set_fontsize(9)
    for at in autotexts:
        at.set_color(COLORS["bg"]); at.set_fontweight("bold"); at.set_fontsize(9)

    ax.set_facecolor(COLORS["panel"])
    ax.set_title("Emergency Vehicle Type Distribution", color=COLORS["text"],
                 fontsize=10, fontweight="bold")


def plot_signal_status(ax, signals_df):
    """Stacked bar showing signal action counts."""
    action_counts = signals_df["recommended_action"].value_counts()
    action_color  = {"FORCE GREEN": COLORS["green"],
                     "HOLD":        COLORS["yellow"],
                     "NORMAL":      COLORS["subtext"]}

    bars = ax.bar(action_counts.index, action_counts.values,
                  color=[action_color.get(a, COLORS["blue"]) for a in action_counts.index],
                  edgecolor=COLORS["border"], width=0.5)

    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                str(int(bar.get_height())), ha="center", va="bottom",
                color=COLORS["text"], fontsize=9, fontweight="bold")

    ax.set_facecolor(COLORS["panel"])
    ax.set_title("Signal Pre-emption Actions", color=COLORS["text"],
                 fontsize=10, fontweight="bold")
    ax.set_ylabel("# of Intersections", color=COLORS["subtext"], fontsize=8)
    ax.tick_params(colors=COLORS["subtext"], labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(COLORS["border"])


def build_dashboard(G, traffic_df, ev_df, routes_df, signals_df, stats):
    """Compose the full dashboard figure."""
    fig = plt.figure(figsize=(20, 14), facecolor=COLORS["bg"])
    fig.suptitle(
        "🚨  EMERGENCY VEHICLE PRIORITY SYSTEM  —  City Traffic Intelligence Dashboard",
        color=COLORS["text"], fontsize=16, fontweight="bold", y=0.98
    )

    gs = gridspec.GridSpec(3, 4, figure=fig,
                           left=0.05, right=0.97,
                           top=0.92, bottom=0.06,
                           hspace=0.45, wspace=0.35)

    # ── KPI strip ──────────────────────────────
    kpi_ax = fig.add_subplot(gs[0, :])
    kpi_ax.set_facecolor(COLORS["panel"])
    kpi_ax.axis("off")

    kpis = [
        ("🚦 Intersections",      stats["total_intersections"]),
        ("🚗 Traffic Records",    f"{stats['total_records']:,}"),
        ("📊 Avg Congestion",     stats["avg_congestion_score"]),
        ("🔴 High Congestion",    f"{stats['high_congestion_pct']}%"),
        ("🚑 Emergency Vehicles", stats["total_emergency_vehicles"]),
        ("⏱ Avg Time Saved",     f"{stats['avg_time_saved_s']}s"),
        ("📈 Avg Efficiency",     f"{stats['avg_efficiency_pct']}%"),
        ("⚡ Total Time Saved",   f"{stats['total_time_saved_s']}s"),
    ]

    for i, (label, value) in enumerate(kpis):
        x = 0.06 + i * 0.125
        kpi_ax.text(x, 0.75, str(value), transform=kpi_ax.transAxes,
                    fontsize=18, fontweight="bold", color=COLORS["blue"],
                    ha="center")
        kpi_ax.text(x, 0.20, label, transform=kpi_ax.transAxes,
                    fontsize=7.5, color=COLORS["subtext"], ha="center")

    # ── Network map ────────────────────────────
    net_ax = fig.add_subplot(gs[1, :2])
    plot_city_network(net_ax, G, routes_df, signals_df)

    # ── Congestion heatmap ─────────────────────
    cong_ax = fig.add_subplot(gs[1, 2:])
    plot_congestion_heatmap(cong_ax, traffic_df)

    # ── Traffic trend ──────────────────────────
    trend_ax = fig.add_subplot(gs[2, :2])
    plot_traffic_trend(trend_ax, traffic_df)

    # ── Time saved ─────────────────────────────
    saved_ax = fig.add_subplot(gs[2, 2])
    plot_time_saved(saved_ax, routes_df)

    # ── Donut ──────────────────────────────────
    donut_ax = fig.add_subplot(gs[2, 3])
    plot_vehicle_type_dist(donut_ax, ev_df)

    return fig


# ─────────────────────────────────────────────
# 7. REPORTS (printed to console)
# ─────────────────────────────────────────────

def print_report(stats, routes_df, signals_df):
    line = "═" * 60
    print(f"\n{line}")
    print("   EMERGENCY VEHICLE PRIORITY SYSTEM — REPORT")
    print(line)

    print("\n📊  TRAFFIC OVERVIEW")
    print(f"   Total intersections monitored : {stats['total_intersections']}")
    print(f"   Total traffic records         : {stats['total_records']:,}")
    print(f"   Average congestion score      : {stats['avg_congestion_score']} / 3")
    print(f"   High congestion zones         : {stats['high_congestion_pct']}% of readings")

    print("\n🚨  EMERGENCY FLEET")
    print(f"   Total vehicles dispatched : {stats['total_emergency_vehicles']}")
    print(f"   Ambulances  🚑 : {stats['ambulances']}")
    print(f"   Fire Trucks 🚒 : {stats['fire_trucks']}")
    print(f"   Police      🚔 : {stats['police']}")

    print("\n⚡  PRIORITY ROUTING PERFORMANCE")
    print(f"   Average time saved per vehicle : {stats['avg_time_saved_s']} seconds")
    print(f"   Total time saved (all vehicles): {stats['total_time_saved_s']} seconds")
    print(f"   Average routing efficiency     : {stats['avg_efficiency_pct']}%")
    print(f"   Best efficiency achieved       : {stats['max_efficiency_pct']}%")

    print("\n🚦  SIGNAL PRE-EMPTION SUMMARY")
    action_counts = signals_df["recommended_action"].value_counts()
    for action, count in action_counts.items():
        print(f"   {action:<20}: {count} intersections")

    print("\n🗺  VEHICLE ROUTES")
    print(f"   {'ID':<10} {'Type':<12} {'From':<8} {'To':<8} {'Hops':<6} {'Saved(s)':<10} {'Eff%'}")
    print(f"   {'-'*65}")
    for _, row in routes_df.dropna(subset=["path"]).iterrows():
        print(f"   {row['vehicle_id']:<10} {row['vehicle_type']:<12} "
              f"{row['origin']:<8} {row['destination']:<8} "
              f"{row['path_length']:<6} {row['time_saved_s']:<10} {row['efficiency_pct']}%")

    print(f"\n{line}\n")


# ─────────────────────────────────────────────
# 8. MAIN
# ─────────────────────────────────────────────

import sys
import io

# Set UTF-8 encoding for stdout/stderr to handle emojis on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def main():
    print("Emergency Vehicle Priority System - Starting simulation...\n")

    # --- Generate data ---
    print("Generating datasets...")
    traffic_df = generate_traffic_dataset(n_intersections=12, n_records=500)
    ev_df      = generate_emergency_vehicle_data(n_vehicles=8)

    # --- Build graph ---
    print("Building city road network...")
    G = build_city_graph()
    G = apply_traffic_to_graph(G, traffic_df)

    # --- Route all emergency vehicles ---
    print("Computing priority routes...")
    routes_df = compute_all_routes(G, ev_df)

    # --- Signal priority ---
    print("Calculating signal pre-emption actions...")
    signals_df = compute_signal_priority(traffic_df, routes_df)

    # --- Analytics ---
    stats = compute_analytics(traffic_df, ev_df, routes_df)

    # --- Console report ---
    print_report(stats, routes_df, signals_df)

    # --- Dashboard ---
    print("Rendering dashboard...")
    fig = build_dashboard(G, traffic_df, ev_df, routes_df, signals_df, stats)

    output_path = "outputs/emergency_vehicle_dashboard.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    print(f"Dashboard saved -> {output_path}\n")
    # plt.show() # Commented out for non-interactive execution


if __name__ == "__main__":
    main()
