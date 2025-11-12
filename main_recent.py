"""
gnn_rl_route_optimizer_full.py

GNN + RL (REINFORCE) route optimization toy.
- Builds a k-NN graph of deliveries (simple adjacency matrix)
- GCN-style message passing implemented in plain PyTorch
- Pointer-style decoder with attention & masking
- Reward = negative total route time (minutes) computed from travel_time_matrix
- Synthetic data generator for Jadavpur / Salt Lake areas

Author: ChatGPT (GPT-5 Thinking mini)
"""

import math
import random
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import List, Tuple, Dict

# -------------------------
# Utilities: haversine + jitter
# -------------------------
def haversine_km(a_lat, a_lon, b_lat, b_lon):
    R = 6371.0
    a1 = math.radians(a_lat)
    b1 = math.radians(b_lat)
    dlat = a1 - b1
    dlon = math.radians(a_lon - b_lon)
    d = math.sin(dlat/2)**2 + math.cos(a1)*math.cos(b1)*math.sin(dlon/2)**2
    return 2 * R * math.asin(math.sqrt(d))

def jitter_location(lat, lon, max_meters=800):
    brng = random.random() * 2 * math.pi
    dist_km = random.random() * (max_meters / 1000.0)
    R = 6371.0
    lat2 = lat + (dist_km / R) * (180 / math.pi) * math.cos(brng)
    lon2 = lon + (dist_km / R) * (180 / math.pi) * math.sin(brng) / math.cos(math.radians(lat))
    return lat2, lon2

KOLKATA_POINTS = {
    "Jadavpur": (22.4868, 88.3636),
    "Salt Lake": (22.5756, 88.4273),
    "Garia": (22.4707, 88.3926),
    "Tollygunge": (22.4863, 88.3437),
}

# -------------------------
# Synthetic dataset generator
# -------------------------
def generate_sample_manifest(center_name=None, n_deliveries=6):
    if center_name is None:
        center_name = random.choice(list(KOLKATA_POINTS.keys()))
    center = KOLKATA_POINTS[center_name]
    deliveries = []
    for i in range(n_deliveries):
        lat, lon = jitter_location(center[0], center[1], max_meters=1200)
        deliveries.append({
            "id": f"{center_name[:3].upper()}_D{i:02d}",
            "customer_name": f"C_{i}",
            "address": f"{i} {center_name} Road",
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "priority": random.choice(["low","medium","high"]),
            "package_size": random.choice(["small","medium","large"]),
            "fragile": bool(random.random() < 0.3)
        })
    # a few weather points near center
    weather = []
    for _ in range(6):
        wlat, wlon = jitter_location(center[0], center[1], max_meters=2400)
        weather.append({
            "lat": round(wlat,6),
            "lon": round(wlon,6),
            "temp_c": round(random.uniform(22, 34),1),
            "conditions": random.choice(["clear","cloudy","rain","heavy_rain"])
        })
    # traffic segments among some pairs
    traffic = []
    ids = [d["id"] for d in deliveries]
    for _ in range(max(8, n_deliveries*2)):
        a = random.choice(ids)
        b = random.choice(ids)
        if a==b: continue
        a_rec = next(d for d in deliveries if d["id"]==a)
        b_rec = next(d for d in deliveries if d["id"]==b)
        base_km = max(0.1, haversine_km(a_rec["lat"], a_rec["lon"], b_rec["lat"], b_rec["lon"]))
        congestion = round(min(0.95, random.random()),3)
        avg_sp = round(max(5, 50*(1-congestion) + random.uniform(-5,5)),1)
        traffic.append({
            "segment_id": f"{a}_{b}",
            "start":[a_rec["lat"], a_rec["lon"]],
            "end":[b_rec["lat"], b_rec["lon"]],
            "congestion_level": congestion,
            "avg_speed_kmph": avg_sp
        })
    manifest = {"deliveries": deliveries, "depot": {"lat": center[0], "lon": center[1]}}
    return manifest, {"weather": weather}, {"traffic": traffic}

# -------------------------
# Feature builder & travel-time
# -------------------------
def safe_load_json(obj):
    if isinstance(obj, str):
        return json.loads(obj)
    return obj

def nearest_weather(lat, lon, weather_points):
    best=None; bd=1e9
    for w in weather_points:
        d = (w["lat"]-lat)**2 + (w["lon"]-lon)**2
        if d < bd:
            bd = d; best = w
    return best

def estimate_edge_travel_time(a_lat, a_lon, b_lat, b_lon, traffic_segments, weather_factor=1.0):
    base_km = haversine_km(a_lat,a_lon,b_lat,b_lon)
    # if there's a traffic segment with near endpoints, use its speed
    for seg in traffic_segments:
        sa, sb = seg["start"], seg["end"]
        if haversine_km(a_lat,a_lon, sa[0], sa[1]) < 0.3 and haversine_km(b_lat,b_lon, sb[0], sb[1]) < 0.3:
            speed = max(3.0, seg["avg_speed_kmph"] * (1.0 - 0.15*seg["congestion_level"]))
            t = base_km / speed * 60.0
            return t * weather_factor
    # fallback
    if len(traffic_segments)>0:
        avg_cong = sum(s["congestion_level"] for s in traffic_segments)/len(traffic_segments)
    else:
        avg_cong = 0.25
    speed = max(5.0, 30*(1-0.6*avg_cong))
    t = base_km / speed * 60.0
    return t * weather_factor

def build_instance_features(manifest_json, weather_json, traffic_json):
    # robust parsing
    manifest_json = safe_load_json(manifest_json)
    weather_json = safe_load_json(weather_json)
    traffic_json = safe_load_json(traffic_json)
    if isinstance(weather_json, dict) and "weather" in weather_json:
        weather_points = weather_json["weather"]
    elif isinstance(weather_json, list):
        weather_points = weather_json
    else:
        weather_points = []

    if isinstance(traffic_json, dict) and "traffic" in traffic_json:
        traffic_segments = traffic_json["traffic"]
    elif isinstance(traffic_json, list):
        traffic_segments = traffic_json
    else:
        traffic_segments = []

    deliveries = manifest_json.get("deliveries", manifest_json)
    depot = manifest_json.get("depot", {"lat": deliveries[0]["lat"], "lon": deliveries[0]["lon"]})

    # nodes: depot first then deliveries
    nodes = [{"id":"DEPOT", "lat":depot["lat"], "lon":depot["lon"], "priority":"none","package_size":"none","fragile":False}] + deliveries

    # build node features: 7 dims = [lat_norm, lon_norm, priority, size, fragile, temp_norm, congestion]
    lats = [n["lat"] for n in nodes]
    lons = [n["lon"] for n in nodes]
    min_lat, max_lat = min(lats), max(lats)
    min_lon, max_lon = min(lons), max(lons)
    def norm(x, lo, hi):
        return 0.0 if hi==lo else (x - lo) / (hi-lo)

    feat_list=[]
    for n in nodes:
        lat, lon = n["lat"], n["lon"]
        lat_n = norm(lat, min_lat, max_lat)
        lon_n = norm(lon, min_lon, max_lon)
        pr_map = {"low":0.2, "medium":0.6, "high":1.0, "none":0.0}
        ps_map = {"small":0.3, "medium":0.6, "large":1.0, "none":0.0}
        pr = pr_map.get(n.get("priority","none"), 0.5)
        ps = ps_map.get(n.get("package_size","none"), 0.5)
        frag = 1.0 if n.get("fragile",False) else 0.0
        # nearest weather
        if weather_points:
            w = nearest_weather(lat, lon, weather_points)
            temp = w.get("temp_c",28) if w else 28
            temp_n = min(1.0, max(0.0, (temp-10)/30.0))
        else:
            temp_n = 0.5
        # nearest traffic for node
        if traffic_segments:
            # find nearest segment start
            t = min(traffic_segments, key=lambda t_: (t_["start"][0]-lat)**2 + (t_["start"][1]-lon)**2)
            cong = float(t.get("congestion_level", 0.5))
        else:
            cong = 0.5
        feat_list.append([lat_n, lon_n, pr, ps, frag, temp_n, cong])

    X = np.array(feat_list, dtype=np.float32)  # shape (N,7)

    # travel time matrix
    N = len(nodes)
    tt = np.zeros((N,N), dtype=np.float32)
    for i in range(N):
        for j in range(N):
            if i==j: tt[i,j]=0.0; continue
            a = nodes[i]; b = nodes[j]
            # compute weather factor using nearest points to endpoints
            wa = nearest_weather(a["lat"], a["lon"], weather_points) if weather_points else None
            wb = nearest_weather(b["lat"], b["lon"], weather_points) if weather_points else None
            conds = []
            if wa: conds.append(wa.get("conditions","clear"))
            if wb: conds.append(wb.get("conditions","clear"))
            weather_factor = 1.0
            if any(c in ["heavy_rain","storm"] for c in conds): weather_factor=1.4
            elif any(c=="rain" for c in conds): weather_factor=1.2
            tt[i,j] = estimate_edge_travel_time(a["lat"], a["lon"], b["lat"], b["lon"], traffic_segments, weather_factor)
    return nodes, X, tt

# -------------------------
# Graph builder (k-NN adjacency)
# -------------------------
def build_knn_edge_index(X_coords: np.ndarray, k=4):
    # X_coords shape (N,2) lat/lon normalized. Build symmetric adjacency
    N = X_coords.shape[0]
    dists = np.sum((X_coords[:,None,:] - X_coords[None,:,:])**2, axis=-1)
    edge_index = []
    for i in range(N):
        neigh = np.argsort(dists[i])  # includes self at pos0
        cnt = 0
        for j in neigh:
            if j==i: continue
            edge_index.append((i,j))
            cnt += 1
            if cnt >= k: break
    # make symmetric
    edges = set(edge_index)
    for (i,j) in list(edges):
        edges.add((j,i))
    edge_index = np.array(list(edges)).T.astype(np.int64)  # shape (2, E)
    return edge_index

# -------------------------
# Simple GCN (2-layer) in PyTorch (no PyG)
# -------------------------
class SimpleGCN(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor, edge_index: np.ndarray):
        """
        x: (N, in_dim)
        edge_index: np.array shape (2, E) of int indices
        We'll do mean-aggregation manually.
        """
        N = x.size(0)
        # first layer: message pass
        h = self.act(self.lin1(x))
        # aggregate neighbors mean
        agg = torch.zeros_like(h)
        src = edge_index[0]; dst = edge_index[1]
        # accumulate sums
        agg.index_add_(0, torch.tensor(dst, dtype=torch.long, device=x.device), h[src])
        # degree
        deg = torch.zeros(N, device=x.device).index_add_(0, torch.tensor(dst, dtype=torch.long, device=x.device), torch.ones(len(dst), device=x.device))
        deg = deg.clamp(min=1.0).unsqueeze(1)
        h = (h + agg / deg)  # residual-ish
        h = self.act(h)
        # second layer
        h2 = self.act(self.lin2(h))
        # final aggregate
        agg2 = torch.zeros_like(h2)
        agg2.index_add_(0, torch.tensor(dst, dtype=torch.long, device=x.device), h2[src])
        deg2 = torch.zeros(N, device=x.device).index_add_(0, torch.tensor(dst, dtype=torch.long, device=x.device), torch.ones(len(dst), device=x.device))
        deg2 = deg2.clamp(min=1.0).unsqueeze(1)
        out = (h2 + agg2 / deg2)
        return out  # (N, hidden_dim)

# -------------------------
# Pointer decoder (attention + masking) and policy wrapper
# -------------------------
class PointerDecoder(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.Wq = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.Wk = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, node_embeddings: torch.Tensor, hidden: torch.Tensor, mask: torch.Tensor, greedy=False):
        # node_embeddings: (N, H), hidden: (H,)
        q = self.Wq(hidden).unsqueeze(0)         # (1, H)
        k = self.Wk(node_embeddings)             # (N, H)
        scores = self.v(torch.tanh(q + k)).squeeze(-1)  # (N,)
        scores = scores.masked_fill(mask==0, -1e9)
        probs = torch.softmax(scores, dim=0)
        if greedy:
            idx = torch.argmax(probs).unsqueeze(0)   # (1,)
            logp = torch.log(probs[idx])
            return idx, logp
        else:
            m = torch.distributions.Categorical(probs)
            idx = m.sample().unsqueeze(0)  # keep shape (1,)
            logp = m.log_prob(idx).squeeze(0)
            return idx, logp

class GNNPolicy(nn.Module):
    def __init__(self, node_feat_dim=7, hidden_dim=128):
        super().__init__()
        self.encoder = SimpleGCN(node_feat_dim, hidden_dim)
        self.decoder = PointerDecoder(hidden_dim)
        self.hidden_proj = nn.Linear(hidden_dim, hidden_dim)
        self.gru_cell = nn.GRUCell(hidden_dim, hidden_dim)

    def forward_once(self, X: torch.Tensor, edge_index: np.ndarray, greedy=False):
        """
        Run one sequence generation and return:
         - order indices list (length N)
         - log_probs list (length N) (for sampled mode)
        """
        node_emb = self.encoder(X, edge_index)  # (N, H)
        N = node_emb.size(0)
        hidden = torch.tanh(self.hidden_proj(node_emb.mean(dim=0)))  # (H,)
        mask = torch.ones(N, dtype=torch.bool, device=X.device)
        order = []
        logps = []
        for step in range(N):
            idx_tensor, logp = self.decoder(node_emb, hidden, mask, greedy=greedy)
            idx = int(idx_tensor.item())
            order.append(idx)
            logps.append(logp if isinstance(logp, torch.Tensor) else torch.tensor(logp))
            mask[idx] = False
            # update hidden with selected node embedding
            selected_emb = node_emb[idx].unsqueeze(0)  # (1,H)
            hidden = self.gru_cell(selected_emb, hidden.unsqueeze(0)).squeeze(0)
        logps = torch.stack(logps)  # (N,)
        return order, logps

    def forward(self, X: torch.Tensor, edge_index: np.ndarray, greedy=False):
        return self.forward_once(X, edge_index, greedy=greedy)

# -------------------------
# Route cost & reward
# -------------------------
def route_time_from_order(order_idx_sequence: List[int], travel_time_matrix: np.ndarray):
    total = 0.0
    cur = 0  # start at depot index 0
    for idx in order_idx_sequence:
        total += travel_time_matrix[cur, idx]
        cur = idx
    total += travel_time_matrix[cur, 0]  # return to depot
    return total

# -------------------------
# Trainer using REINFORCE (batch of instances)
# -------------------------
class Trainer:
    def __init__(self, model: GNNPolicy, lr=1e-3, device='cpu'):
        self.model = model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.device = device
        self.baseline = None

    def train_on_instance(self, manifest, weather, traffic, epochs=50):
        nodes, X_np, tt = build_instance_features(manifest, weather, traffic)
        edge_index = build_knn_edge_index(X_np[:, :2], k=4)  # use lat/lon normalized for knn
        X = torch.tensor(X_np, dtype=torch.float32, device=self.device)
        edge_index_t = edge_index  # numpy array (2, E)
        tt_mat = tt  # numpy

        self.model.train()
        for ep in range(epochs):
            order, logps = self.model(X, edge_index_t, greedy=False)
            # logps shape (N,)
            # compute reward (negative route time)
            reward = - route_time_from_order(order, tt_mat)
            reward_tensor = torch.tensor(reward, dtype=torch.float32, device=self.device)

            # baseline moving avg
            if self.baseline is None:
                self.baseline = reward_tensor.item()
            self.baseline = 0.95*self.baseline + 0.05*reward_tensor.item()
            advantage = reward_tensor - self.baseline

            # sum logprob
            logp_sum = logps.sum()
            loss = -(advantage * logp_sum)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
            self.optimizer.step()

            if (ep % max(1, epochs//5) == 0) or ep==epochs-1:
                print(f" ep {ep+1}/{epochs} loss={loss.item():.4f} reward={reward:.2f} baseline={self.baseline:.2f}")

    def predict(self, manifest, weather, traffic):
        nodes, X_np, tt = build_instance_features(manifest, weather, traffic)
        edge_index = build_knn_edge_index(X_np[:, :2], k=4)
        X = torch.tensor(X_np, dtype=torch.float32, device=self.device)
        order, _ = self.model(X, edge_index, greedy=True)
        ordered_node_ids = [nodes[i]["id"] for i in order]
        total_minutes = route_time_from_order(order, tt)
        return {"ordered_node_ids": ordered_node_ids, "route_minutes": total_minutes, "nodes": nodes}

# -------------------------
# Demo / CLI
# -------------------------
def demo_small_run(device='cpu'):
    print("Generating 4-manifest sample, training quickly on one instance for demo...")
    manifest, weather, traffic = generate_sample_manifest("Jadavpur", n_deliveries=6)
    print(manifest)
    print(weather)
    print(traffic)
    # build model
    model = GNNPolicy(node_feat_dim=7, hidden_dim=128)
    trainer = Trainer(model, lr=1e-3, device=device)

    print("Training on the single generated instance for 30 epochs...")
    print(manifest)
    print(weather)
    print(traffic)
    trainer.train_on_instance(manifest, weather, traffic, epochs=30)

    print("Predicting route (greedy) on the same instance:")
    pred = trainer.predict(manifest, weather, traffic)
    print("Ordered node ids:", pred["ordered_node_ids"])
    print(f"Estimated route minutes: {pred['route_minutes']:.2f}")

if __name__ == "__main__":
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    demo_small_run(device='cpu')
