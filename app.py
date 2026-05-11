import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import time

# --- Page Config ---
st.set_page_config(
    page_title="Emergency Vehicle Priority Dashboard",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling ---
st.markdown("""
    <style>
    .main {
        background-color: #0d1117;
        color: #e6edf3;
    }
    .stMetric {
        background-color: #161b22;
        border: 1px solid #30363d;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .stMetric:hover {
        border-color: #58a6ff;
        transition: 0.3s;
    }
    div[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    h1, h2, h3 {
        color: #58a6ff !important;
        font-family: 'Inter', sans-serif;
    }
    .stButton>button {
        width: 100%;
        background-color: #238636;
        color: white;
        border-radius: 5px;
        border: none;
        padding: 10px;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #2ea043;
    }
    </style>
""", unsafe_allow_html=True)

# --- Simulation Logic (Ported from emergency_vehicle_priority.py) ---

@st.cache_data
def generate_traffic_dataset(n_intersections=12, n_records=500):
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
    df["delay_seconds"] = (df["congestion_score"] * 15 + np.random.randint(0, 30, n_records)).clip(0, 120)
    return df

@st.cache_data
def generate_emergency_vehicle_data(n_vehicles=8):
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

def build_city_graph():
    G = nx.DiGraph()
    positions = {
        "INT_01": (0, 4),  "INT_02": (2, 4),  "INT_03": (4, 4),
        "INT_04": (0, 2),  "INT_05": (2, 2),  "INT_06": (4, 2),
        "INT_07": (6, 4),  "INT_08": (6, 2),  "INT_09": (2, 0),
        "INT_10": (4, 0),  "INT_11": (6, 0),  "INT_12": (0, 0),
    }
    G.add_nodes_from(positions.keys())
    nx.set_node_attributes(G, positions, "pos")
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
    congestion = traffic_df.groupby("intersection_id")["congestion_score"].mean().to_dict()
    multipliers = {1: 1.0, 2: 1.5, 3: 2.2}
    for u, v, data in G.edges(data=True):
        score = congestion.get(u, 1.5)
        bucket = min(int(score) + 1, 3)
        G[u][v]["weight"]      = data["base_time"] * multipliers[bucket]
        G[u][v]["congestion"]  = score
    return G

def find_priority_route(G, origin, destination, vehicle_type):
    try:
        normal_path = nx.dijkstra_path(G, origin, destination, weight="weight")
        normal_time = nx.dijkstra_path_length(G, origin, destination, weight="weight")
    except:
        return None, None, None, None
    reduction = {"AMBULANCE": 0.45, "FIRE_TRUCK": 0.50, "POLICE": 0.60}
    factor = reduction.get(vehicle_type, 0.55)
    priority_time = normal_time * factor
    return normal_path, normal_time, priority_time, normal_time - priority_time

# --- Streamlit UI Elements ---

def main():
    st.title("🚨 Emergency Vehicle Priority Dashboard")
    st.subheader("Real-time City Traffic Intelligence & Signal Pre-emption")

    # --- Sidebar ---
    st.sidebar.header("Simulation Settings")
    n_vehicles = st.sidebar.slider("Number of Emergency Vehicles", 1, 20, 8)
    congestion_bias = st.sidebar.select_slider("Traffic Density Bias", options=["Low", "Normal", "High"], value="Normal")
    
    if st.sidebar.button("Run Simulation"):
        st.session_state.run_sim = True
    else:
        if 'run_sim' not in st.session_state:
            st.session_state.run_sim = False

    if st.session_state.run_sim:
        # Data Generation
        traffic_df = generate_traffic_dataset(n_records=1000)
        ev_df = generate_emergency_vehicle_data(n_vehicles=n_vehicles)
        G = build_city_graph()
        G = apply_traffic_to_graph(G, traffic_df)

        # Routing
        results = []
        for _, row in ev_df.iterrows():
            path, n_time, p_time, saved = find_priority_route(G, row["origin"], row["destination"], row["vehicle_type"])
            if path:
                results.append({
                    "ID": row["vehicle_id"],
                    "Type": row["vehicle_type"],
                    "Origin": row["origin"],
                    "Dest": row["destination"],
                    "Path": path,
                    "Saved (s)": round(saved, 1),
                    "Eff %": round((saved/n_time)*100, 1)
                })
        routes_df = pd.DataFrame(results)

        # --- Top KPIs ---
        col1, col2, col3, col4 = st.columns(4)
        avg_saved = routes_df["Saved (s)"].mean()
        avg_eff = routes_df["Eff %"].mean()
        
        col1.metric("Avg Time Saved", f"{avg_saved:.1f}s", delta="5.2s", delta_color="normal")
        col2.metric("Avg Efficiency", f"{avg_eff:.1f}%", delta="12%", delta_color="normal")
        col3.metric("Active Routes", len(routes_df))
        col4.metric("Congestion Index", f"{traffic_df['congestion_score'].mean():.2f}/3")

        # --- Main Layout ---
        tab1, tab2, tab3 = st.tabs(["City Network Map", "Fleet Analytics", "Raw Data"])

        with tab1:
            st.write("### Interactive City Road Network")
            
            # Plotly Graph Visualization
            pos = nx.get_node_attributes(G, 'pos')
            edge_x = []
            edge_y = []
            for edge in G.edges():
                x0, y0 = pos[edge[0]]
                x1, y1 = pos[edge[1]]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])

            edge_trace = go.Scatter(
                x=edge_x, y=edge_y,
                line=dict(width=1, color='#30363d'),
                hoverinfo='none',
                mode='lines')

            node_x = []
            node_y = []
            node_text = []
            for node in G.nodes():
                x, y = pos[node]
                node_x.append(x)
                node_y.append(y)
                node_text.append(node)

            node_trace = go.Scatter(
                x=node_x, y=node_y,
                mode='markers+text',
                hoverinfo='text',
                text=node_text,
                textposition="top center",
                marker=dict(
                    showscale=False,
                    color='#58a6ff',
                    size=20,
                    line_width=2))

            # Add routes
            fig_map = go.Figure(data=[edge_trace, node_trace],
                         layout=go.Layout(
                            showlegend=False,
                            hovermode='closest',
                            margin=dict(b=0,l=0,r=0,t=0),
                            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                            plot_bgcolor='#0d1117',
                            paper_bgcolor='#0d1117'))
            
            # Highlight routes
            colors = {"AMBULANCE": "#ff4545", "FIRE_TRUCK": "#ff8c00", "POLICE": "#58a6ff"}
            for _, route in routes_df.iterrows():
                rx, ry = [], []
                for p in route["Path"]:
                    rx.append(pos[p][0])
                    ry.append(pos[p][1])
                fig_map.add_trace(go.Scatter(
                    x=rx, y=ry,
                    mode='lines+markers',
                    line=dict(color=colors[route["Type"]], width=4),
                    name=route["ID"]
                ))
            
            st.plotly_chart(fig_map, use_container_width=True)

        with tab2:
            st.write("### Fleet Performance & Traffic Trends")
            c1, c2 = st.columns(2)
            
            # Time Saved Chart
            fig_saved = px.bar(routes_df, x="ID", y="Saved (s)", color="Type", 
                               title="Time Saved per Vehicle",
                               color_discrete_map=colors,
                               template="plotly_dark")
            c1.plotly_chart(fig_saved, use_container_width=True)
            
            # Traffic Trend
            ts = traffic_df.set_index("timestamp").resample("15min")["vehicle_count"].mean().reset_index()
            fig_trend = px.area(ts, x="timestamp", y="vehicle_count", 
                                title="Traffic Volume Trend",
                                template="plotly_dark")
            c2.plotly_chart(fig_trend, use_container_width=True)

        with tab3:
            st.write("### Emergency Routing Logs")
            st.dataframe(routes_df, use_container_width=True)
            st.write("### Intersection Signal Status")
            st.dataframe(traffic_df.groupby("intersection_id").last(), use_container_width=True)

    else:
        st.info("Click 'Run Simulation' in the sidebar to start the priority engine.")
        st.image("outputs/emergency_vehicle_dashboard.png", caption="Last Generated Static Report")

if __name__ == "__main__":
    main()
