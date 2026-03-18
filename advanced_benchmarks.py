import json
import os
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random

from model import SpatioTemporalModel

# Configs matching benchmark.py
EPOCHS = 1
LR = 0.001

def run_advanced_benchmarks(dataset_train, dataset_val):
    seq_len = len(dataset_train[0][0])
    criterion = nn.MSELoss()
    
    os.makedirs('experiment_logs', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file_path = f'experiment_logs/advanced_{timestamp}.log'
    
    log_content = "="*60 + "\n"
    # Force full determinism
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    results = {}
    
    # 1. Full GNN (Validation Baseline for Seed 42)
    def train_and_eval(train_data, val_data, name, masked_indices=None, val_team_idx=None):
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)
        
        model = SpatioTemporalModel(seq_len=seq_len)
        opt = optim.Adam(model.parameters(), lr=LR)
        
        for epoch in range(EPOCHS):
            model.train()
            for seq, target in train_data:
                # CRITICAL: Prepare data without in-place mutation of the original dataset
                processed_seq = []
                for g in seq:
                    g_new = g.clone()
                    if masked_indices:
                        g_new.x = g_new.x.clone() # Ensure tensor is cloned
                        g_new.x[:, masked_indices] = 0.0
                    if val_team_idx is not None:
                        g_new.x = g_new.x.clone()
                        g_new.x[:, val_team_idx] = 0.0
                    processed_seq.append(g_new)
                
                opt.zero_grad()
                loss = criterion(model(processed_seq), target)
                loss.backward()
                opt.step()
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for seq, target in val_data:
                processed_seq = []
                for g in seq:
                    g_new = g.clone()
                    if masked_indices:
                        g_new.x = g_new.x.clone()
                        g_new.x[:, masked_indices] = 0.0
                    if val_team_idx is not None:
                        g_new.x = g_new.x.clone()
                        g_new.x[:, val_team_idx] = 0.0
                    processed_seq.append(g_new)
                val_loss += criterion(model(processed_seq), target).item()
        return val_loss / len(val_data)

    print("[1] Training Full Proposed GNN...")
    results['Full GNN'] = train_and_eval(dataset_train, dataset_val, "Full")
    print(f" -> MSE: {results['Full GNN']:.6f}")

    print("[2] Training Ablated GNN (No Velocity)...")
    results['No Velocity'] = train_and_eval(dataset_train, dataset_val, "No Velocity", masked_indices=[2, 3])
    print(f" -> MSE: {results['No Velocity']:.6f}")

    print("[3] Training Ablated GNN (No Team Identity)...")
    results['No Team ID'] = train_and_eval(dataset_train, dataset_val, "No Team ID", val_team_idx=4)
    print(f" -> MSE: {results['No Team ID']:.6f}")

    # Log to file
    log_content += "\n".join([f"{k.ljust(20)}: {v:.6f}" for k, v in results.items()])
    with open(log_file_path, 'w') as f: f.write(log_content)
    
    # 3. Synchronize with Central results.json
    results_json_path = 'results.json'
    if os.path.exists(results_json_path):
        with open(results_json_path, 'r') as f: full_r = json.load(f)
    else:
        full_r = {"metadata": {"timestamp": timestamp}, "aggregate_metrics": {}}

    full_r['ablations'] = {
        'full_gnn_mse': results['Full GNN'],
        'ablation_no_velocity_mse': results['No Velocity'],
        'ablation_no_team_id_mse': results['No Team ID']
    }
    
    # Save to latest and timestamped
    json_ts = f"experiment_logs/results_advanced_{timestamp}.json"
    for j_path in [results_json_path, json_ts]:
        with open(j_path, 'w') as f:
            json.dump(full_r, f, indent=4)
            
    print(f"\nAblation results synced to:\n - {results_json_path}\n - {json_ts}")

if __name__ == "__main__":
    from graph_builder import create_graph_from_frame
    from data_preprocessing import load_tracking, transform_coordinates, merge_tracking_data, calc_velocity
    from xt_calculator import get_future_xt_target
    import argparse
    import glob
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='SkillCorner_opendata/metrica_format')
    args = parser.parse_args()

    print("[INFO] Extracting multi-game evaluation dataset for ABLATION from", args.data_dir)
    dataset_train, dataset_val = [], []
    
    match_dirs = [os.path.join(args.data_dir, d) for d in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, d))]
    match_dirs.sort()
    
    split_idx = int(0.8 * len(match_dirs))
    train_dirs = match_dirs[:split_idx]
    val_dirs = match_dirs[split_idx:]
    
    def process_match_dir(m_dir, is_train=False):
        m_id = os.path.basename(m_dir)
        try:
            home = load_tracking(os.path.join(m_dir, f"{m_id}_RawTrackingData_Home_Team.csv"))
            away = load_tracking(os.path.join(m_dir, f"{m_id}_RawTrackingData_Away_Team.csv"))
            tracking = calc_velocity(merge_tracking_data(transform_coordinates(home), transform_coordinates(away)))
            home_pids = set([c.split('_')[1] for c in tracking.columns if c.startswith('Home_') and '_x' in c])
            away_pids = set([c.split('_')[1] for c in tracking.columns if c.startswith('Away_') and '_x' in c])
            
            seqs = []
            stride = 500 if is_train else 1000
            for seq_start in range(1000, len(tracking) - 85, stride): 
                try:
                    base_target = get_future_xt_target(tracking, seq_start + 5, 75)
                    
                    if is_train:
                        aug_types = ['none', 'flip_y', 'noise']
                    else:
                        aug_types = ['none']
                        
                    for aug_type in aug_types:
                        seq = [create_graph_from_frame(tracking.iloc[f], home_pids, away_pids, augment_type=aug_type) for f in range(seq_start, seq_start + 5)]
                        target = torch.tensor([[base_target]], dtype=torch.float)
                        seqs.append((seq, target))
                except Exception:
                    pass
            return seqs
        except Exception as e:
            print(f"Error processing {m_dir}: {e}")
            return []

    for m_dir in train_dirs: dataset_train.extend(process_match_dir(m_dir, is_train=True))
    for m_dir in val_dirs: dataset_val.extend(process_match_dir(m_dir, is_train=False))
        
    print(f"Real Dataset Size -> Train: {len(dataset_train)}, Val: {len(dataset_val)}")
    run_advanced_benchmarks(dataset_train, dataset_val)
