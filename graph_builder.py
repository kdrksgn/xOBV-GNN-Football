import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data

def create_graph_from_frame(frame, home_players, away_players, augment_type='none'):
    """
    Converts a single tracking frame into a PyTorch Geometric Data object.
    Nodes: 22 Players + 1 Ball
    Node Features [x, y, vx, vy, team_id]
    Edges: Fully connected (for self-attention) or distance-based Threshold.
    
    augment_type: 'none', 'flip_x', 'flip_y', 'flip_xy' applies spatial tracking flip augmentations smoothly.
    """
    node_features = []
    
    def process_features(x, y, vx, vy, team_id):
        if np.isnan(vx): vx = 0.0
        if np.isnan(vy): vy = 0.0
        if np.isnan(x) or np.isnan(y):
            x, y = 0.0, 0.0
        
        # SkillCorner Coordinates mapped [0, 1] linearly from boundaries usually.
        # But we must apply mirroring robustly.
        if augment_type == 'flip_y':
            y = 1.0 - y
            vy = -vy
        elif augment_type == 'noise':
            # Add small random noise (stddev 0.01 in normalized coords is roughly 1m)
            x += np.random.normal(0, 0.005)
            y += np.random.normal(0, 0.005)
            x = np.clip(x, 0.0, 1.0)
            y = np.clip(y, 0.0, 1.0)
            
        return [x, y, vx, vy, team_id]
        
    for pid in home_players:
        node_features.append(process_features(
            frame.get(f'Home_{pid}_x', np.nan),
            frame.get(f'Home_{pid}_y', np.nan),
            frame.get(f'Home_{pid}_vx', 0.0),
            frame.get(f'Home_{pid}_vy', 0.0),
            0
        ))
            
    for pid in away_players:
        node_features.append(process_features(
            frame.get(f'Away_{pid}_x', np.nan),
            frame.get(f'Away_{pid}_y', np.nan),
            frame.get(f'Away_{pid}_vx', 0.0),
            frame.get(f'Away_{pid}_vy', 0.0),
            1
        ))
            
    node_features.append(process_features(
        frame.get('Ball_x', np.nan),
        frame.get('Ball_y', np.nan),
        0.0, 0.0, 2
    ))
        
    x_tensor = torch.tensor(node_features, dtype=torch.float)
    
    num_nodes = x_tensor.shape[0]
    
    # Edges: Fully connected graph (every node connected to every other node)
    # This prepares it for a Transformer/GAT where attention weights distances
    edge_index = []
    edge_attr = []
    
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j:
                edge_index.append([i, j])
                
                # Calculate distance between nodes as edge feature
                dist = np.sqrt((x_tensor[i,0] - x_tensor[j,0])**2 + (x_tensor[i,1] - x_tensor[j,1])**2)
                edge_attr.append([dist])
                
    edge_index_tensor = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr_tensor = torch.tensor(edge_attr, dtype=torch.float)
    
    data = Data(x=x_tensor, edge_index=edge_index_tensor, edge_attr=edge_attr_tensor)
    return data

if __name__ == "__main__":
    from data_preprocessing import load_tracking, transform_coordinates, merge_tracking_data, calc_velocity
    
    game1_home = load_tracking("sample-data/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Home_Team.csv")
    game1_away = load_tracking("sample-data/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Away_Team.csv")
    game1_home = transform_coordinates(game1_home)
    game1_away = transform_coordinates(game1_away)
    tracking = merge_tracking_data(game1_home, game1_away)
    tracking = calc_velocity(tracking)
    
    # Extract unique player IDs from columns
    home_pids = set([c.split('_')[1] for c in tracking.columns if c.startswith('Home_') and '_x' in c])
    away_pids = set([c.split('_')[1] for c in tracking.columns if c.startswith('Away_') and '_x' in c])
    
    frame_idx = 1000
    frame = tracking.iloc[frame_idx]
    
    graph_data = create_graph_from_frame(frame, home_pids, away_pids)
    print("Graph Data for frame 1000:")
    print(f"Nodes: {graph_data.num_nodes}")
    print(f"Edges: {graph_data.num_edges}")
    print(f"Node Feature Shape: {graph_data.x.shape}")
    print(f"Edge Feature Shape: {graph_data.edge_attr.shape}")
