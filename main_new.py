import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import random

# ============================================================
# 1️⃣  PointerPolicy — the GNN-RL route model
# ============================================================

class PointerPolicy(nn.Module):
    def __init__(self, node_dim=7, hidden_dim=128):
        super().__init__()
        self.encoder = nn.Linear(node_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, hidden_dim)
        self.pointer = nn.Linear(hidden_dim, 1)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        """
        x : [batch_size, num_nodes, node_dim]
        Returns attention weights (probabilities) as route selection logits.
        """
        h = torch.relu(self.encoder(x))
        d = torch.relu(self.decoder(h))
        attn = self.pointer(d)
        probs = self.softmax(attn.squeeze(-1))
        return probs


# ============================================================
# 2️⃣  Safe JSON feature builder
# ============================================================

def build_instance_features(delivery, weather, traffic):
    """
    Combine delivery, weather, and traffic info into numeric node features.
    Handles strings, dicts, and lists safely.
    """
    # --- Parse JSON strings automatically if needed ---
    if isinstance(weather, str):
        weather = json.loads(weather)
    if isinstance(traffic, str):
        traffic = json.loads(traffic)
    if isinstance(delivery, str):
        delivery = json.loads(delivery)

    # --- Extract list content if nested ---
    if isinstance(weather, dict) and "weather" in weather:
        weather = weather["weather"]
    if isinstance(traffic, dict) and "traffic" in traffic:
        traffic = traffic["traffic"]
    if isinstance(delivery, dict) and "deliveries" in delivery:
        deliveries = delivery["deliveries"]
    else:
        deliveries = delivery

    features = []

    def norm(x, min_val, max_val):
        return (x - min_val) / (max_val - min_val + 1e-6)

    # Extract lat/lon for normalization
    all_lats = [d["lat"] for d in deliveries]
    all_lons = [d["lon"] for d in deliveries]
    min_lat, max_lat = min(all_lats), max(all_lats)
    min_lon, max_lon = min(all_lons), max(all_lons)

    for d in deliveries:
        lat, lon = d["lat"], d["lon"]
        lat_n = norm(lat, min_lat, max_lat)
        lon_n = norm(lon, min_lon, max_lon)

        priority_map = {"low": 0.2, "medium": 0.6, "high": 1.0}
        size_map = {"small": 0.3, "medium": 0.6, "large": 1.0}

        priority = priority_map.get(d.get("priority", "medium"), 0.5)
        size = size_map.get(d.get("package_size", "medium"), 0.5)
        fragile = 1.0 if d.get("fragile", False) else 0.0

        # --- Find nearest weather record ---
        if isinstance(weather, list) and len(weather) > 0:
            w = min(weather, key=lambda w_: (w_["lat"] - lat)**2 + (w_["lon"] - lon)**2)
            temp_factor = norm(w.get("temp_c", 25), 10, 40)
        else:
            temp_factor = 0.5

        # --- Find nearest traffic segment ---
        if isinstance(traffic, list) and len(traffic) > 0:
            t = min(traffic, key=lambda t_: (t_["start"][0] - lat)**2 + (t_["start"][1] - lon)**2)
            congestion_factor = float(t.get("congestion_level", 0.5))
        else:
            congestion_factor = 0.5

        features.append([
            lat_n, lon_n, priority, size, fragile, temp_factor, congestion_factor
        ])

    return torch.tensor(np.array(features), dtype=torch.float32)


# ============================================================
# 3️⃣  Training & Route Prediction Functions
# ============================================================

def train_policy(model, optimizer, deliveries, weather, traffic, epochs=200):
    print("🔄 Training route optimization policy...")
    model.train()

    for epoch in range(epochs):
        x = build_instance_features(deliveries, weather, traffic).unsqueeze(0)  # [1, N, D]
        probs = model(x)

        # Random baseline for simplicity — in practice, you’d compute route cost/reward
        reward = torch.mean(probs)

        loss = -reward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 20 == 0:
            print(f"Epoch {epoch}: loss={loss.item():.4f}")

    print("✅ Training complete!\n")


def predict_route(model, deliveries, weather, traffic):
    model.eval()
    x = build_instance_features(deliveries, weather, traffic).unsqueeze(0)
    with torch.no_grad():
        probs = model(x)
    order = torch.argsort(-probs, dim=1).squeeze(0).tolist()
    route = [deliveries["deliveries"][i]["id"] for i in order]
    print("🚚 Optimized Route Order:", route)
    return route


# ============================================================
# 4️⃣  Sample synthetic data for Jadavpur & Salt Lake
# ============================================================

def generate_sample_data():
    delivery = {
        "deliveries": [
            {"id": "D001", "customer_name": "Amit", "address": "Jadavpur", "lat": 22.493, "lon": 88.369, "priority": "high", "package_size": "small", "fragile": True},
            {"id": "D002", "customer_name": "Rina", "address": "Salt Lake", "lat": 22.586, "lon": 88.417, "priority": "medium", "package_size": "medium", "fragile": False},
            {"id": "D003", "customer_name": "Sourav", "address": "Garia", "lat": 22.459, "lon": 88.396, "priority": "low", "package_size": "large", "fragile": False},
            {"id": "D004", "customer_name": "Priya", "address": "Tollygunge", "lat": 22.492, "lon": 88.355, "priority": "high", "package_size": "medium", "fragile": True},
        ]
    }

    weather = [
        {"lat": 22.49, "lon": 88.37, "temp_c": 30, "conditions": "Sunny"},
        {"lat": 22.58, "lon": 88.42, "temp_c": 29, "conditions": "Cloudy"},
        {"lat": 22.46, "lon": 88.39, "temp_c": 32, "conditions": "Hot"},
    ]

    traffic = [
        {"segment_id": "T1", "start": [22.49, 88.37], "end": [22.58, 88.42], "congestion_level": 0.6, "avg_speed_kmph": 25},
        {"segment_id": "T2", "start": [22.46, 88.39], "end": [22.49, 88.37], "congestion_level": 0.3, "avg_speed_kmph": 40},
    ]

    return delivery, weather, traffic


# ============================================================
# 5️⃣  Run Training & Prediction
# ============================================================

if __name__ == "__main__":
    torch.manual_seed(42)
    delivery, weather, traffic = generate_sample_data()

    model = PointerPolicy(node_dim=7, hidden_dim=128)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Train
    train_policy(model, optimizer, delivery, weather, traffic, epochs=100)

    # Predict route for new (same format) input
    predict_route(model, delivery, weather, traffic)
