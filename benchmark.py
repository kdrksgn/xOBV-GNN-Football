import json
import csv
import os
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from scipy.stats import ttest_rel, bootstrap

from model import SpatioTemporalModel

# Baseline configs
NUM_SEEDS = 3
EPOCHS = 15
LR = 0.001

class BaselineLSTM(nn.Module):
    def __init__(self, input_dim=150, hidden_dim=64, num_layers=2):
        super(BaselineLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size=input_dim, 
                            hidden_size=hidden_dim, 
                            num_layers=num_layers, 
                            batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x_seq):
        out, _ = self.lstm(x_seq)
        pred = self.fc(out[:, -1, :])
        return pred

def flatten_graph_sequence(seq_graphs, max_dim=150):
    seq_flat = []
    for data in seq_graphs:
        flat_x = data.x.view(-1)
        if flat_x.size(0) < max_dim:
            flat_x = torch.cat([flat_x, torch.zeros(max_dim - flat_x.size(0), dtype=flat_x.dtype, device=flat_x.device)])
        elif flat_x.size(0) > max_dim:
            flat_x = flat_x[:max_dim]
        seq_flat.append(flat_x)
    return torch.stack(seq_flat, dim=0).unsqueeze(0)

def run_benchmarks_with_logging(dataset_train, dataset_val):
    seq_len = len(dataset_train[0][0])
    
    os.makedirs('experiment_logs', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file_path = f'experiment_logs/benchmark_{timestamp}.log'
    
    gnn_results, lstm_results, rf_results = [], [], []
    csv_rows = []
    
    log_content = "="*60 + "\n"
    log_content += f"ROBUST BENCHMARKING SUITE ({timestamp})\n"
    log_content += "="*60 + "\n"
    log_content += f"Seeds: {NUM_SEEDS} | Epochs: {EPOCHS} | Train Size: {len(dataset_train)}\n\n"
    
    # Pre-flatten data for RF for speed
    X_train_rf, y_train_rf = [], []
    for seq, target in dataset_train:
        X_train_rf.append(flatten_graph_sequence(seq).view(-1).numpy())
        y_train_rf.append(target.item())
    
    X_val_rf, y_val_rf = [], []
    for seq, target in dataset_val:
        X_val_rf.append(flatten_graph_sequence(seq).view(-1).numpy())
        y_val_rf.append(target.item())

    # Force full determinism
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    for seed in range(NUM_SEEDS):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        
        msg = f"--- [Seed {seed+1}/{NUM_SEEDS}] ---\n"
        print(msg, end='')
        log_content += msg
        
        # 1. GNN
        gnn_model = SpatioTemporalModel(seq_len=seq_len)
        gnn_opt = optim.Adam(gnn_model.parameters(), lr=LR)
        criterion = nn.MSELoss()
        
        for epoch in range(EPOCHS):
            gnn_model.train()
            for seq, target in dataset_train:
                gnn_opt.zero_grad()
                loss = criterion(gnn_model(seq), target)
                loss.backward()
                gnn_opt.step()
        
        gnn_model.eval()
        m_gnn = sum(criterion(gnn_model(s), t).item() for s, t in dataset_val) / len(dataset_val)
        gnn_results.append(m_gnn)
        
        # 2. LSTM
        lstm_model = BaselineLSTM()
        lstm_opt = optim.Adam(lstm_model.parameters(), lr=LR)
        for epoch in range(EPOCHS):
            lstm_model.train()
            for seq, target in dataset_train:
                lstm_opt.zero_grad()
                loss = criterion(lstm_model(flatten_graph_sequence(seq)), target)
                loss.backward()
                lstm_opt.step()
        
        lstm_model.eval()
        m_lstm = sum(criterion(lstm_model(flatten_graph_sequence(s)), t).item() for s, t in dataset_val) / len(dataset_val)
        lstm_results.append(m_lstm)
        
        # 3. RF
        rf = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=seed)
        rf.fit(X_train_rf, y_train_rf)
        m_rf = mean_squared_error(y_val_rf, rf.predict(X_val_rf))
        rf_results.append(m_rf)
        
        res_msg = f"  GNN: {m_gnn:.6f} | LSTM: {m_lstm:.6f} | RF: {m_rf:.6f}\n"
        print(res_msg, end='')
        log_content += res_msg
        
        for m_name, m_val in [('SpatioTemporalGNN', m_gnn), ('BaselineLSTM', m_lstm), ('RandomForest', m_rf)]:
            csv_rows.append({'timestamp': timestamp, 'seed': seed, 'model': m_name, 'mse': m_val})

    # Stats
    t_stat, p_val = ttest_rel(gnn_results, lstm_results)
    diffs = np.array(lstm_results) - np.array(gnn_results)
    res_boot = bootstrap((diffs,), np.mean, confidence_level=0.95, random_state=42)
    ci = res_boot.confidence_interval
    
    summary = "\n" + "="*60 + "\n"
    summary += "FINAL EXPERIMENT SUMMARY\n"
    summary += "="*60 + "\n"
    summary += f"GNN MSE: {np.mean(gnn_results):.6f} +/- {np.std(gnn_results):.6f}\n"
    summary += f"LSTM MSE: {np.mean(lstm_results):.6f} +/- {np.std(lstm_results):.6f}\n"
    summary += f"RF MSE: {np.mean(rf_results):.6f} +/- {np.std(rf_results):.6f}\n"
    summary += f"Paired T-Test (GNN vs LSTM) p-val: {p_val:.6f}\n"
    summary += f"95% CI (GNN Advantage): [{ci.low:.6f}, {ci.high:.6f}]\n"
    summary += "="*60 + "\n"
    
    print(summary)
    log_content += summary
    with open(log_file_path, 'w') as f: f.write(log_content)
    
    # Export Timestamped and Latest CSV
    csv_ts = f"experiment_logs/metrics_{timestamp}.csv"
    csv_latest = 'metrics.csv'
    
    for c_path in [csv_ts, csv_latest]:
        with open(c_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['timestamp', 'seed', 'model', 'mse'])
            writer.writeheader()
            writer.writerows(csv_rows)
        
    # Export Timestamped and Latest JSON
    results_json = {
        'metadata': {
            'timestamp': timestamp,
            'num_seeds': NUM_SEEDS,
            'train_game': 1,
            'val_game': 2
        },
        'aggregate_metrics': {
            'SpatioTemporalGNN': {'mean_mse': float(np.mean(gnn_results)), 'std_mse': float(np.std(gnn_results))},
            'BaselineLSTM': {'mean_mse': float(np.mean(lstm_results)), 'std_mse': float(np.std(lstm_results))},
            'RandomForest': {'mean_mse': float(np.mean(rf_results)), 'std_mse': float(np.std(rf_results))}
        },
        'statistical_tests': {
            'paired_t_test_p_value': float(p_val),
            'bootstrap_95_ci_gnn_minus_lstm_mse': [float(ci.low), float(ci.high)]
        }
    }
    
    json_ts = f"experiment_logs/results_{timestamp}.json"
    json_latest = "results.json"
    
    for j_path in [json_ts, json_latest]:
        with open(j_path, 'w') as f:
            json.dump(results_json, f, indent=4)
            
    print(f"\nArtifacts generated:\n - {log_file_path}\n - {csv_ts}\n - {json_ts}\n - Latest pointers: results.json, metrics.csv")

if __name__ == "__main__":
    from graph_builder import create_graph_from_frame
    from data_preprocessing import load_tracking, transform_coordinates, merge_tracking_data, calc_velocity
    from xt_calculator import get_future_xt_target
    import argparse
    import glob

    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='SkillCorner_opendata/metrica_format')
    args = parser.parse_args()

    dataset_train, dataset_val = [], []
    print(f"[INFO] Extracting multi-game evaluation dataset from {args.data_dir}...")
    
    match_dirs = [os.path.join(args.data_dir, d) for d in os.listdir(args.data_dir) if os.path.isdir(os.path.join(args.data_dir, d))]
    match_dirs.sort() # Ensure determinism
    
    # 80/20 split based on full matches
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
            
            # Use smaller stride for training (temporal shift augmentation) to extract more samples
            # But let's avoid multi-hour parsing delays. Stride 500 (~20 seconds) provides ~150 augmented samples per match.
            stride = 500 if is_train else 1000
            
            for seq_start in range(1000, len(tracking) - 85, stride): 
                try:
                    base_target = get_future_xt_target(tracking, seq_start + 5, 75)
                    
                    if is_train:
                        aug_types = ['none', 'flip_y', 'noise']
                    else:
                        aug_types = ['none']
                        
                    for aug in aug_types:
                        seq = [create_graph_from_frame(tracking.iloc[f], home_pids, away_pids, augment_type=aug) for f in range(seq_start, seq_start + 5)]
                        target = torch.tensor([[base_target]], dtype=torch.float)
                        seqs.append((seq, target))
                except Exception:
                    pass
            return seqs
        except Exception as e:
            print(f"Error processing {m_dir}: {e}")
            return []

    for m_dir in train_dirs:
        dataset_train.extend(process_match_dir(m_dir, is_train=True))
    for m_dir in val_dirs:
        dataset_val.extend(process_match_dir(m_dir, is_train=False))
        
    print(f"[INFO] Loaded {len(dataset_train)} train seqs and {len(dataset_val)} val seqs from {len(match_dirs)} full matches.")
    # Safe augmentations applied cleanly to ALL baselines!
    run_benchmarks_with_logging(dataset_train, dataset_val)
