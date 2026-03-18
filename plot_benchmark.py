import json
import matplotlib.pyplot as plt
import os
import sys

# Ensure visual consistency
plt.style.use('seaborn-v0_8-darkgrid')

RES_PATH = "results.json"

if not os.path.exists(RES_PATH):
    print(f"[ERROR] {RES_PATH} not found. Run benchmark.py and advanced_benchmarks.py first.")
    sys.exit(1)

with open(RES_PATH, "r") as f:
    data = json.load(f)

# --- Content Validation Layer ---
agg = data.get('aggregate_metrics', {})
required_keys = ['SpatioTemporalGNN', 'BaselineLSTM', 'RandomForest'] 
missing = [k for k in required_keys if k not in agg]

if missing:
    print(f"[ERROR] results.json is missing required aggregate metrics: {missing}")
    print("Please run `python benchmark.py` to generate model comparison data.")
    sys.exit(1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# --- Plot 1: Model Benchmarks (Aggregate Metrics) ---
agg = data.get('aggregate_metrics', {})
models = ['RandomForest', 'BaselineLSTM', 'SpatioTemporalGNN']
display_names = ['Random Forest', 'Baseline LSTM', 'Proposed GNN']

means = [agg.get(m, {}).get('mean_mse', 0) for m in models]
stds = [agg.get(m, {}).get('std_mse', 0) for m in models]

x_pos = range(len(models))
bars1 = ax1.bar(x_pos, means, yerr=stds, align='center', alpha=0.9, ecolor='black', capsize=10, 
                color=['#95a5a6', '#e74c3c', '#2ecc71'])

ax1.set_ylabel('Mean Squared Error (Real)')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(display_names)
ax1.set_title(f'Match-Level Holdout Performance ({data.get("metadata", {}).get("num_seeds", 5)} Seeds)')

for bar in bars1:
    yval = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.0001, f'{yval:.5f}', ha='center', va='bottom', fontweight='bold')

# --- Plot 2: Ablation Study (Feature Importance) ---
ablations = data.get('ablations', {})
if ablations:
    ab_keys = ['ablation_no_team_id_mse', 'ablation_no_velocity_mse', 'full_gnn_mse']
    ab_labels = ['No Team ID', 'No Velocity', 'Full GNN']
    ab_vals = [ablations.get(k, 0) for k in ab_keys]
    
    y_pos = range(len(ab_labels))
    bars2 = ax2.barh(y_pos, ab_vals, align='center', alpha=0.8, color=['#f39c12', '#f39c12', '#3498db'])
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(ab_labels)
    ax2.invert_yaxis()
    ax2.set_xlabel('Validation MSE')
    ax2.set_title('GNN Feature Ablation Protocol')

    for bar in bars2:
        xval = bar.get_width()
        ax2.text(xval + 0.0001, bar.get_y() + bar.get_height()/2.0, f'{xval:.5f}', ha='left', va='center', fontweight='bold')
else:
    ax2.text(0.5, 0.5, "Ablation data missing in results.json\nRun advanced_benchmarks.py", ha='center', va='center')

plt.tight_layout()
out_file = "benchmark_results.png"
plt.savefig(out_file, dpi=300, bbox_inches='tight')
print(f"[SUCCESS] {out_file} generated from real data.")
