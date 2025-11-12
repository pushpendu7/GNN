
print("🚀 Starting GNN-RL Route Optimizer...")

import json
import math
import random
import time
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

# --------------------
# Utilities / Data gen
# --------------------

KOLKATA_POINTS = {
    # approximate lat/lon pairs for neighborhoods (useful centers)
    "Jadavpur": (22.4868, 88.3636),
    "Salt Lake": (22.5756, 88.4273),
    "Salt Lake Sector V": (22.5742, 88.4294),
    "Tollygunge": (22.4863, 88.3437),
    "New Alipore": (22.5284, 88.3173),
}

def haversine_km(a_lat, a_lon, b_lat, b_lon):
    R = 6371.0
    la = math.radians(a_lat)
    lb = math.radians(b_lat)
    dlat = la - lb
    dlon = math.radians(a_lon - b_lon)
    d = math.sin(dlat/2)**2 + math.cos(la)*math.cos(lb)*math.sin(dlon/2)**2
    return 2 * R * math.asin(math.sqrt(d))

def jitter_location(lat, lon, max_meters=800):
    # random displacement up to max_meters
    brng = random.random() * 2 * math.pi
    dist_km = random.random() * (max_meters / 1000.0)
    R = 6371.0
    lat2 = lat + (dist_km / R) * (180 / math.pi) * math.cos(brng)
    lon2 = lon + (dist_km / R) * (180 / math.pi) * math.sin(brng) / math.cos(math.radians(lat))
    return lat2, lon2

def generate_sample_jsons(num_manifests=200, deliveries_per_manifest_range=(6, 12), out_prefix="sample"):
    """
    Generate JSON files for training: delivery manifests, traffic segments, weather points.
    Saves to disk as: out_prefix_deliveries.jsonl, out_prefix_traffic.jsonl, out_prefix_weather.jsonl
    Each line is one JSON dataset for a manifest.
    """
    deliveries_all = []
    traffic_all = []
    weather_all = []

    for mi in range(num_manifests):
        center_name = random.choice(list(KOLKATA_POINTS.keys()))
        center = KOLKATA_POINTS[center_name]
        n = random.randint(*deliveries_per_manifest_range)
        deliveries = []
        for i in range(n):
            lat, lon = jitter_location(center[0], center[1], max_meters=1200)
            rec = {
                "id": f"M{mi:03d}_D{i:02d}",
                "customer_name": f"Customer_{mi}_{i}",
                "address": f"{i} {center_name} Street",
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "priority": random.choice(["low", "medium", "high"]),
                "package_size": random.choice(["small", "medium", "large"]),
                "fragile": random.choice([True, False]),
            }
            deliveries.append(rec)

        # create some weather points (nearby) - a few for interpolation
        weather_points = []
        for wi in range(6):
            wlat, wlon = jitter_location(center[0], center[1], max_meters=2500)
            weather_points.append({
                "lat": round(wlat, 6),
                "lon": round(wlon, 6),
                "temp_c": round(random.uniform(20, 35), 1),
                "conditions": random.choice(["clear", "rain", "cloudy", "heavy_rain", "storm"])
            })

        # create traffic segments connecting pairs of deliveries (sparse)
        traffic_segments = []
        # make some segments among deliveries plus a couple long road segments
        sample_pairs = []
        ids = [d["id"] for d in deliveries]
        for _ in range(max(8, n*2)):
            a = random.choice(ids)
            b = random.choice(ids)
            if a == b: continue
            if (a,b) in sample_pairs: continue
            sample_pairs.append((a,b))
            a_rec = next(d for d in deliveries if d["id"] == a)
            b_rec = next(d for d in deliveries if d["id"] == b)
            seg_len_km = max(0.2, haversine_km(a_rec["lat"], a_rec["lon"], b_rec["lat"], b_rec["lon"]))
            # congestion depends on time and region: random
            congestion = min(0.99, random.random() * 0.8 + (0.1 if random.random() < 0.1 else 0))
            avg_speed = max(5, 40 * (1 - congestion) + random.uniform(-5, 5))  # km/h
            traffic_segments.append({
                "segment_id": f"{a}_{b}",
                "start": [a_rec["lat"], a_rec["lon"]],
                "end": [b_rec["lat"], b_rec["lon"]],
                "congestion_level": round(congestion, 3),
                "avg_speed_kmph": round(avg_speed, 1)
            })

        deliveries_all.append({"deliveries": deliveries, "depot": {"lat": center[0], "lon": center[1]}})
        weather_all.append({"weather": weather_points})
        traffic_all.append({"traffic": traffic_segments})

    # Save as .jsonl (one dataset per line) for ease of loading
    with open(f"{out_prefix}_deliveries.jsonl", "w") as f:
        for rec in deliveries_all:
            f.write(json.dumps(rec) + "\n")
    with open(f"{out_prefix}_weather.jsonl", "w") as f:
        for rec in weather_all:
            f.write(json.dumps(rec) + "\n")
    with open(f"{out_prefix}_traffic.jsonl", "w") as f:
        for rec in traffic_all:
            f.write(json.dumps(rec) + "\n")

    print(f"Generated {len(deliveries_all)} manifests -> {out_prefix}_deliveries.jsonl, _weather.jsonl, _traffic.jsonl")

# --------------------
# Feature builder
# --------------------

def load_jsonl(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f]

def nearest_weather_for_point(lat, lon, weather_points):
    # simple nearest neighbor
    best = None
    bestd = 1e9
    for w in weather_points:
        d = haversine_km(lat, lon, w["lat"], w["lon"])
        if d < bestd:
            bestd = d
            best = w
    return best

def estimate_edge_travel_time(a_lat, a_lon, b_lat, b_lon, traffic_segments, weather_effect=1.0):
    # If there's a traffic segment that matches start/end roughly, use its speed
    base_km = haversine_km(a_lat, a_lon, b_lat, b_lon)
    # try to match any traffic segment where start near a and end near b
    for seg in traffic_segments:
        sa, sb = seg["start"], seg["end"]
        if haversine_km(a_lat, a_lon, sa[0], sa[1]) < 0.3 and haversine_km(b_lat, b_lon, sb[0], sb[1]) < 0.3:
            speed = max(3.0, seg["avg_speed_kmph"] * (1.0 - 0.15 * seg["congestion_level"]))
            t = base_km / speed * 60.0  # minutes
            return t * weather_effect
    # fallback: assume city avg 30 km/h scaled by traffic average congestion
    if len(traffic_segments) > 0:
        avg_cong = sum(s["congestion_level"] for s in traffic_segments) / len(traffic_segments)
    else:
        avg_cong = 0.2
    speed = max(5.0, 30 * (1 - 0.6 * avg_cong))
    t = base_km / speed * 60.0
    return t * weather_effect

def build_instance_features(manifest_json: dict, weather_json: dict, traffic_json: dict):
    """
    Produces a feature matrix for all nodes (depot + deliveries), and pairwise estimated travel times matrix.
    Returns:
      nodes: list of node dicts
      X: np.array shape (N, feat_dim)
      travel_time_matrix: np.array NxN (minutes)
    """
    deliveries = manifest_json["deliveries"]
    depot = manifest_json.get("depot", {"lat": deliveries[0]["lat"], "lon": deliveries[0]["lon"]})
    nodes = []
    nodes.append({"id": "DEPOT", "lat": depot["lat"], "lon": depot["lon"], "priority": "none", "package_size": "none", "fragile": False})

    for d in deliveries:
        nodes.append(d)

    weather_points = weather_json["weather"]
    traffic_segments = traffic_json["traffic"]
    N = len(nodes)
    feat_list = []
    for nd in nodes:
        w = nearest_weather_for_point(nd["lat"], nd["lon"], weather_points)
        # encode categorical -> numeric
        pr = {"low": 0, "medium": 0.5, "high": 1, "none": 0}[nd.get("priority", "none")]
        ps = {"small": 0, "medium": 0.5, "large": 1, "none": 0}[nd.get("package_size", "none")]
        frag = 1.0 if nd.get("fragile", False) else 0.0
        temp = w["temp_c"] if w else 28.0
        cond = {"clear": 0.0, "cloudy": 0.3, "rain": 0.7, "heavy_rain": 1.0, "storm": 1.2}
        cond_val = cond.get(w["conditions"], 0.3) if w else 0.3
        feat = [nd["lat"], nd["lon"], pr, ps, frag, temp, cond_val]
        feat_list.append(feat)

    X = np.array(feat_list, dtype=np.float32)

    # travel time matrix (minutes) considering traffic + weather factor (rain slows)
    tt = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        for j in range(N):
            if i == j:
                tt[i, j] = 0.0
                continue
            a = nodes[i]; b = nodes[j]
            # weather effect: if either node has bad weather, slow down
            wa = nearest_weather_for_point(a["lat"], a["lon"], weather_points)
            wb = nearest_weather_for_point(b["lat"], b["lon"], weather_points)
            conds = [wa["conditions"] if wa else "clear", wb["conditions"] if wb else "clear"]
            weather_factor = 1.0
            if "heavy_rain" in conds or "storm" in conds:
                weather_factor = 1.4
            elif "rain" in conds:
                weather_factor = 1.2
            tt[i, j] = estimate_edge_travel_time(a["lat"], a["lon"], b["lat"], b["lon"], traffic_segments, weather_factor)
    return nodes, X, tt
import torch
import numpy as np

import torch
import numpy as np

def build_instance_features(delivery, weather, traffic):
    """
    Combine delivery, weather, and traffic info into numeric node features.
    Handles both dict and list JSON structures.
    """

    # If data came in as dicts with top-level keys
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
            temp_factor = norm(w["temp_c"], 10, 40)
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

# --------------------
# Pointer-like Policy Network (PyTorch)
# --------------------

class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.fc = nn.Linear(input_dim, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        h = torch.relu(self.fc(x))
        out, hn = self.gru(h)
        # out: (batch, seq_len, hidden_dim)
        return out, hn.squeeze(0)  # take final hidden as context

class PointerDecoder(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.Wq = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.Wk = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)
        self.gru_cell = nn.GRUCell(hidden_dim, hidden_dim)

    def forward(self, encoder_outputs, hidden, mask):
        # encoder_outputs: (batch, seq_len, hidden_dim)
        # hidden: (batch, hidden_dim) current decoder state
        # mask: (batch, seq_len) 1 for available nodes, 0 for masked
        q = self.Wq(hidden).unsqueeze(1)  # (batch,1,H)
        k = self.Wk(encoder_outputs)      # (batch,seq_len,H)
        scores = self.v(torch.tanh(q + k)).squeeze(-1)  # (batch, seq_len)
        scores = scores.masked_fill(mask == 0, -1e9)
        probs = torch.softmax(scores, dim=-1)
        # choose index (sampling to allow REINFORCE). But for inference use greedy (argmax)
        return probs

# Full policy: encoder -> decode selecting permutation
class PointerPolicy_1(nn.Module):
    def __init__(self, input_dim, hidden_dim, device='cpu'):
        super().__init__()
        self.encoder = Encoder(input_dim, hidden_dim)
        self.decoder = PointerDecoder(hidden_dim)
        self.hidden_proj = nn.Linear(hidden_dim, hidden_dim)
        self.device = device

    def forward(self, x, greedy=False):
        """
        x: (batch, seq_len, input_dim)
        Returns selected order indexes and logprobs
        """
        batch, seq_len, _ = x.size()
        enc_out, context = self.encoder(x)  # enc_out: (batch, seq_len, H)
        dec_state = torch.tanh(self.hidden_proj(context))  # (batch, H)
        mask = torch.ones(batch, seq_len, device=self.device)
        orders = []
        log_probs = []
        for step in range(seq_len):
            probs = self.decoder(enc_out, dec_state, mask)
            if greedy:
                idx = probs.argmax(dim=1)
            else:
                m = torch.distributions.Categorical(probs)
                idx = m.sample()
                log_p = m.log_prob(idx)
                log_probs.append(log_p)
            # append and mask out chosen indices
            orders.append(idx)
            # update mask
            mask[torch.arange(batch), idx] = 0.0
            # update dec_state by "reading" the chosen encoder output
            gather = enc_out[torch.arange(batch), idx, :]  # (batch, H)
            dec_state = self.gru_cell(gather, dec_state)
        if greedy:
            return torch.stack(orders, dim=1), None
        else:
            # stack log_probs -> (batch, seq_len)
            logp = torch.stack(log_probs, dim=1)
            return torch.stack(orders, dim=1), logp


import torch
import torch.nn as nn
import torch.nn.functional as F

class PointerPolicy(nn.Module):
    def __init__(self, node_dim=7, hidden_dim=128, **kwargs):
        super().__init__()
        # backward compatibility
        if "input_dim" in kwargs:
            node_dim = kwargs["input_dim"]
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim

        # Node embedding layer (for lat, lon, priority, etc.)
        self.encoder = nn.Linear(node_dim, hidden_dim)
        self.gru_cell = nn.GRUCell(node_dim, hidden_dim)

        # Attention layers for pointer mechanism
        self.attn_W1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.attn_W2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.attn_v = nn.Linear(hidden_dim, 1, bias=False)

    def forward_1(self, node_features, mask=None):
        """
        node_features: (N_nodes, node_dim)
        mask: (N_nodes,) where 1=available, 0=already visited
        """
        N = node_features.size(0)
        hidden = self.encoder(node_features).mean(0)  # initial hidden state
        outputs = []

        if mask is None:
            mask = torch.ones(N, device=node_features.device)

        for _ in range(N):
            # compute attention scores
            W1h = self.attn_W1(node_features)  # (N, hidden_dim)
            W2s = self.attn_W2(hidden).unsqueeze(0)  # (1, hidden_dim)
            scores = self.attn_v(torch.tanh(W1h + W2s)).squeeze(-1)

            # apply mask to ignore visited nodes
            scores = scores - 1e9 * (1 - mask)
            probs = F.softmax(scores, dim=0)
            selected = torch.multinomial(probs, 1).item()

            outputs.append(selected)
            mask[selected] = 0  # mark as visited

            # update hidden state based on selected node
            hidden = self.gru_cell(node_features[selected].unsqueeze(0), hidden.unsqueeze(0)).squeeze(0)

        return outputs
    def forward(self, node_features, mask=None, greedy=False):
        """
        node_features: (N_nodes, node_dim)
        mask: (N_nodes,) where 1=available, 0=already visited
        greedy: if True, pick max-probability node instead of sampling
        """
        N = node_features.size(0)
        hidden = self.encoder(node_features).mean(0)  # initial hidden state
        outputs = []

        if mask is None:
            mask = torch.ones(N, device=node_features.device)

        for _ in range(N):
            # compute attention scores
            W1h = self.attn_W1(node_features)  # (N, hidden_dim)
            W2s = self.attn_W2(hidden).unsqueeze(0)  # (1, hidden_dim)
            scores = self.attn_v(torch.tanh(W1h + W2s)).squeeze(-1)

            # apply mask to ignore visited nodes
            scores = scores - 1e9 * (1 - mask)
            probs = F.softmax(scores, dim=0)

            # choose next node
            if greedy:
                selected = torch.argmax(probs).item()
            else:
                selected = torch.multinomial(probs, 1).item()

            outputs.append(selected)
            mask[selected] = 0  # mark as visited

            # update hidden state
            hidden = self.gru_cell(
                node_features[selected].unsqueeze(0),
                hidden.unsqueeze(0)
            ).squeeze(0)

        return outputs

# --------------------
# Environment & reward
# --------------------

def route_time_from_order(order_idx_sequence: List[int], travel_time_matrix: np.ndarray):
    # order_idx_sequence includes depot (0) as starting point? We'll assume we get indices of deliveries starting from 1...N-1
    # We will start at depot (0), visit nodes in sequence, and return to depot.
    tt = travel_time_matrix
    total = 0.0
    cur = 0  # depot index is 0
    for idx in order_idx_sequence:
        total += tt[cur, idx]
        cur = idx
    total += tt[cur, 0]  # return to depot
    return total

# --------------------
# Training loop (REINFORCE)
# --------------------

class Trainer:
    def __init__(self, model: PointerPolicy, lr=1e-3, device='cpu'):
        self.model = model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.device = device
        self.baseline = None

    def train_on_batch(self, batch_instances: List[Tuple[dict, dict, dict]], epochs=1):
        """
        batch_instances: list of tuples (manifest_json, weather_json, traffic_json)
        Each produces variable seq_len; we'll pad to max_len in batch
        """
        self.model.train()
        losses = []
        for ep in range(epochs):
            # Prepare batch tensors
            features_list = []
            tt_matrices = []
            seq_lens = []
            nodes_lists = []
            for manifest, weather, traffic in batch_instances:
                nodes, X, tt = build_instance_features(manifest, weather, traffic)
                # We'll treat depot + deliveries as sequence for pointer net.
                features_list.append(torch.tensor(X, dtype=torch.float32))
                tt_matrices.append(tt)
                seq_lens.append(X.shape[0])
                nodes_lists.append(nodes)
            max_seq = max(seq_lens)
            batch_size = len(features_list)
            # pad features to (batch, max_seq, dim)
            feat_dim = features_list[0].shape[1]
            batch_X = torch.zeros((batch_size, max_seq, feat_dim), dtype=torch.float32, device=self.device)
            mask_valid = torch.zeros((batch_size, max_seq), dtype=torch.bool, device=self.device)
            for i, f in enumerate(features_list):
                L = f.shape[0]
                batch_X[i, :L, :] = f.to(self.device)
                mask_valid[i, :L] = 1
            # forward
            orders_tensor, logps = self.model(batch_X, greedy=False)
            # compute rewards for each sample: we need to consider only valid positions
            batch_rewards = []
            batch_logp_sums = []
            for i in range(batch_size):
                L = seq_lens[i]
                # orders_tensor[i] is length max_seq; but only first L items correspond to actual nodes
                chosen = orders_tensor[i, :L].cpu().numpy().tolist()
                # compute travel time -> but keep in mind chosen indices may include padded 0s if policy picks pad; mask prevented selecting masked items, so safe
                tt = tt_matrices[i]
                # compute reward = negative travel time (we maximize reward)
                r = -route_time_from_order(chosen[1:] , tt) if (L>1) else -route_time_from_order(chosen, tt)
                # There is a nuance: encoder includes depot as node 0; pointer selects nodes among 0..L-1 including depot— we must avoid selecting depot mid-route.
                # To follow simplicity: we assume policy first pick is depot (0) then deliveries; this toy training still learns ordering among deliveries.
                batch_rewards.append(r)
                # sum log probs for valid steps
                if logps is not None:
                    # logps shape (batch, max_seq); sum only first L steps
                    lp = logps[i, :L].sum()
                else:
                    lp = torch.tensor(0.0)
                batch_logp_sums.append(lp)
            rewards = torch.tensor(batch_rewards, dtype=torch.float32, device=self.device)
            logp_sum = torch.stack(batch_logp_sums).to(self.device)
            # baseline
            if self.baseline is None:
                self.baseline = rewards.mean().item()
            # simple baseline update (moving average)
            self.baseline = 0.95 * self.baseline + 0.05 * rewards.mean().item()
            adv = rewards - self.baseline
            # loss = -E[adv * logp_sum]
            loss = -(adv * logp_sum).mean()
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
            self.optimizer.step()
            losses.append(loss.item())
        return float(np.mean(losses))

# --------------------
# Convenience: train on generated dataset
# --------------------

def collate_instances(deliveries_jl, weather_jl, traffic_jl, idxs):
    batch = []
    for i in idxs:
        batch.append((deliveries_jl[i], weather_jl[i], traffic_jl[i]))
    return batch

def quick_train_demo(train_manifests=120, epochs=6, batch_size=8, device='cpu'):
    # Generate sample data files
    generate_sample_jsons(num_manifests=train_manifests, deliveries_per_manifest_range=(6,10), out_prefix="gnnrl")
    del_jl = load_jsonl("gnnrl_deliveries.jsonl")
    we_jl = load_jsonl("gnnrl_weather.jsonl")
    tr_jl = load_jsonl("gnnrl_traffic.jsonl")
    # create model
    sample_nodes, sample_X, sample_tt = build_instance_features(del_jl[0], we_jl[0], tr_jl[0])
    input_dim = sample_X.shape[1]
    model = PointerPolicy(input_dim=input_dim, hidden_dim=128, device=device)
    trainer = Trainer(model, lr=1e-3, device=device)
    print("Training start ...")
    for e in range(epochs):
        # sample random batches
        idxs = list(range(len(del_jl)))
        random.shuffle(idxs)
        losses = []
        for bstart in range(0, len(idxs), batch_size):
            batch_idx = idxs[bstart:bstart+batch_size]
            batch = collate_instances(del_jl, we_jl, tr_jl, batch_idx)
            l = trainer.train_on_batch(batch, epochs=1)
            losses.append(l)
        print(f"Epoch {e+1}/{epochs} mean loss: {np.mean(losses):.4f} baseline: {trainer.baseline:.3f}")
    print("Training finished.")
    return model, (del_jl, we_jl, tr_jl)

# --------------------
# Prediction / route solving
# --------------------

def predict_route(model: PointerPolicy, manifest_json: dict, weather_json: dict, traffic_json: dict, device='cpu'):
    model.eval()
    nodes, X, tt = build_instance_features(manifest_json, weather_json, traffic_json)
    X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        orders, _ = model(X_t, greedy=True)
    order = orders[0].cpu().numpy().tolist()  # sequence of indices into nodes
    # convert to node ids
    node_ids = [nodes[i]["id"] for i in order]
    # compute route time
    # On inference, we interpret sequence after first position as deliveries (if first is depot)
    # Build chosen delivery indices (skip depot index if appears first)
    chosen_indices = order
    total = route_time_from_order(chosen_indices, tt)
    return {"ordered_node_ids": node_ids, "route_minutes": total, "nodes": nodes, "travel_time_matrix": tt.tolist()}

# --------------------
# Example usage (if run as script)
# --------------------
if __name__ == "__main__":
    # quick test: small training and prediction
    device = 'cpu'
    print("Demo: will train briefly and predict on one sample.")
    model, datasets = quick_train_demo(train_manifests=80, epochs=4, batch_size=6, device=device)
    del_jl, we_jl, tr_jl = datasets
    # predict on a fresh sample (regenerate one instance)
    idx = random.randint(0, len(del_jl)-1)
    out = predict_route(model, del_jl[idx], we_jl[idx], tr_jl[idx], device=device)
    print("Predicted order:", out["ordered_node_ids"])
    print(f"Estimated total route time (minutes): {out['route_minutes']:.2f}")
    # Save sample input+prediction
    with open("sample_prediction_output.json", "w") as f:
        json.dump({"manifest": del_jl[idx], "weather": we_jl[idx], "traffic": tr_jl[idx], "prediction": out}, f, indent=2)
    print("Saved sample_prediction_output.json")
