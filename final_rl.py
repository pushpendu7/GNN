import os
import json
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.metrics import pairwise_distances


# -------------------------------------------------
# Generate Synthetic Data (for Kolkata region)
# -------------------------------------------------
def generate_synthetic_data(n_deliveries=6, prefix="train"):
    base_lat, base_lon = 22.54, 88.37  # Jadavpur/Salt Lake region
    deliveries = []
    for i in range(n_deliveries):
        lat = base_lat + random.uniform(-0.03, 0.03)
        lon = base_lon + random.uniform(-0.03, 0.03)
        deliveries.append({
            "id": f"{prefix.upper()}_D{i+1}",
            "customer_name": f"Customer_{i+1}",
            "address": f"Address_{i+1}, Kolkata",
            "lat": lat,
            "lon": lon,
            "priority": random.choice(["low", "medium", "high"]),
            "package_size": random.choice(["small", "medium", "large"]),
            "fragile": random.choice([True, False])
        })

    traffic = [{
        "segment_id": f"S{i}",
        "start": [d["lat"], d["lon"]],
        "end": [d["lat"] + random.uniform(0.005, 0.015), d["lon"] + random.uniform(0.005, 0.015)],
        "congestion_level": random.random(),
        "avg_speed_kmph": random.uniform(10, 40)
    } for i, d in enumerate(deliveries)]

    weather = [{
        "lat": d["lat"],
        "lon": d["lon"],
        "temp_c": random.uniform(20, 38),
        "conditions": random.choice(["Clear", "Rain", "Cloudy"])
    } for d in deliveries]

    os.makedirs("data", exist_ok=True)
    with open(f"data/{prefix}_deliveries.json", "w") as f: json.dump(deliveries, f, indent=2)
    with open(f"data/{prefix}_traffic.json", "w") as f: json.dump(traffic, f, indent=2)
    with open(f"data/{prefix}_weather.json", "w") as f: json.dump(weather, f, indent=2)

    print(f"✅ {prefix.capitalize()} data generated and saved in /data/")
    return deliveries, traffic, weather


# -------------------------------------------------
# Build Feature Matrix
# -------------------------------------------------
def build_features(deliveries, weather, traffic):
    def norm(x, a, b): return (x - a) / (b - a + 1e-6)
    lats = [d["lat"] for d in deliveries]
    lons = [d["lon"] for d in deliveries]
    min_lat, max_lat = min(lats), max(lats)
    min_lon, max_lon = min(lons), max(lons)

    feats = []
    for d in deliveries:
        lat, lon = d["lat"], d["lon"]
        lat_n = norm(lat, min_lat, max_lat)
        lon_n = norm(lon, min_lon, max_lon)
        priority = {"low": 0.2, "medium": 0.6, "high": 1.0}[d["priority"]]
        size = {"small": 0.3, "medium": 0.6, "large": 1.0}[d["package_size"]]
        fragile = 1.0 if d["fragile"] else 0.0
        w = min(weather, key=lambda w_: (w_["lat"] - lat) ** 2 + (w_["lon"] - lon) ** 2)
        temp = norm(w["temp_c"], 15, 40)
        t = min(traffic, key=lambda t_: (t_["start"][0] - lat) ** 2 + (t_["start"][1] - lon) ** 2)
        cong = t["congestion_level"]
        feats.append([lat_n, lon_n, priority, size, fragile, temp, cong])
    return torch.tensor(feats, dtype=torch.float32)


# -------------------------------------------------
# Build Graph edges
# -------------------------------------------------
def build_graph(deliveries):
    n = len(deliveries)
    coords = np.array([[d["lat"], d["lon"]] for d in deliveries])
    dist = pairwise_distances(coords)
    edges = [[i, j] for i in range(n) for j in range(n) if i != j and dist[i, j] < 0.05]
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


# -------------------------------------------------
# GNN-RL Policy Model
# -------------------------------------------------
class GNNRLPolicy(nn.Module):
    def __init__(self, in_dim=7, hidden_dim=64):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.policy_head = nn.Linear(hidden_dim, 1)
        self.softmax = nn.Softmax(dim=0)

    def forward(self, x, edge_index):
        h = torch.relu(self.conv1(x, edge_index))
        h = torch.relu(self.conv2(h, edge_index))
        probs = self.softmax(self.policy_head(h).squeeze(-1))
        return probs


# -------------------------------------------------
# Reward Calculation (route time)
# -------------------------------------------------
def compute_route_time(route, deliveries):
    total = 0.0
    for i in range(len(route) - 1):
        a, b = deliveries[route[i]], deliveries[route[i + 1]]
        dist = math.sqrt((a["lat"] - b["lat"]) ** 2 + (a["lon"] - b["lon"]) ** 2)
        total += dist * random.uniform(800, 1200) / 60.0  # Convert to minutes
    return total


# -------------------------------------------------
# Train Policy (Reinforcement Learning)
# -------------------------------------------------
def train_policy(model, deliveries, traffic, weather, device):
    x = build_features(deliveries, weather, traffic).to(device)
    edge_index = build_graph(deliveries).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(10):
        probs = model(x, edge_index)
        route = torch.multinomial(probs, num_samples=len(deliveries), replacement=False)  # FIXED
        route_idx = [0] + route.tolist() + [0]  # Start and end at depot
        reward = -compute_route_time(route_idx, deliveries)
        loss = -torch.mean(torch.log(probs[route]) * reward)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch+1}/10 | Loss: {loss.item():.4f} | Reward: {reward:.2f}")

    torch.save(model.state_dict(), "gnn_rl_route_optimizer.pkl")
    print("✅ Model saved as gnn_rl_route_optimizer.pkl")


# -------------------------------------------------
# Predict Route (Inference)
# -------------------------------------------------
def predict_route(model, deliveries, traffic, weather, device):
    x = build_features(deliveries, weather, traffic).to(device)
    edge_index = build_graph(deliveries).to(device)
    model.eval()
    with torch.no_grad():
        probs = model(x, edge_index)
        order = torch.argsort(-probs)
        route_idx = [0] + order.tolist() + [0]

    ids = ["DEPOT"] + [deliveries[i]["id"] for i in order] + ["DEPOT"]
    total = compute_route_time(route_idx, deliveries)

    output = {
        "route": ids,
        "coordinates": [
            ["DEPOT", None, None]
        ] + [
            [deliveries[i]["id"], float(deliveries[i]["lat"]), float(deliveries[i]["lon"])]
            for i in order
        ] + [["DEPOT", None, None]],
        "minutes": float(total)
    }

    with open("test_prediction_output.json", "w") as f:
        json.dump(output, f, indent=2)

    print("✅ Prediction saved as test_prediction_output.json")
    print("Optimized Delivery Loop:")
    print(" ➜ ".join(ids))
    print(f"Estimated Total Route Time: {float(total):.2f} minutes")


# -------------------------------------------------
# Main Entry
# -------------------------------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("🚀 Starting GNN-RL Delivery Optimizer...")

    # Generate and train
    deliveries, traffic, weather = generate_synthetic_data(prefix="train")
    model = GNNRLPolicy().to(device)
    train_policy(model, deliveries, traffic, weather, device)

    # Generate test set & predict
    test_deliveries, test_traffic, test_weather = generate_synthetic_data(prefix="test")
    model.load_state_dict(torch.load("gnn_rl_route_optimizer.pkl"))
    predict_route(model, test_deliveries, test_traffic, test_weather, device)
