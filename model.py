import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool

class SpatialGNN(nn.Module):
    """
    Graph Attention Network to capture spatial relationships between
    players and the ball at a single frame. Upgraded to GATv2Conv with residuals.
    """
    def __init__(self, in_channels=5, hidden_channels=32, out_channels=64, heads=2):
        super(SpatialGNN, self).__init__()
        
        self.gat1 = GATv2Conv(in_channels, hidden_channels, heads=heads, edge_dim=1)
        self.gat2 = GATv2Conv(hidden_channels * heads, out_channels, heads=1, edge_dim=1)
        
        # Residual connections
        self.lin1 = nn.Linear(in_channels, hidden_channels * heads)
        self.lin2 = nn.Linear(hidden_channels * heads, out_channels)

    def forward(self, x, edge_index, edge_attr, return_attention_weights=False):
        res1 = self.lin1(x)
        if return_attention_weights:
            x_out, attn1 = self.gat1(x, edge_index, edge_attr=edge_attr, return_attention_weights=True)
            x = F.elu(x_out + res1)
            
            res2 = self.lin2(x)
            x_out, attn2 = self.gat2(x, edge_index, edge_attr=edge_attr, return_attention_weights=True)
            x = x_out + res2
            return x, attn1, attn2
        else:
            x_out = self.gat1(x, edge_index, edge_attr=edge_attr)
            x = F.elu(x_out + res1)
            
            res2 = self.lin2(x)
            x_out = self.gat2(x, edge_index, edge_attr=edge_attr)
            x = x_out + res2
            return x

class SpatioTemporalModel(nn.Module):
    """
    Combines Spatial GNN with a Temporal Sequence Model (Transformer Encoder)
    to process a window of frames.
    """
    def __init__(self, node_in_channels=5, gnn_hidden=32, gnn_out=64, 
                 seq_len=10, transformer_heads=4, transformer_layers=2):
        super(SpatioTemporalModel, self).__init__()
        
        self.spatial_gnn = SpatialGNN(in_channels=node_in_channels, 
                                      hidden_channels=gnn_hidden, 
                                      out_channels=gnn_out)
        
        # We will pool the graph to represent the whole "frame state"
        # Or alternatively, track specific nodes. Let's start with global frame state.
        transformer_dim = gnn_out 
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=transformer_dim, nhead=transformer_heads, batch_first=True)
        self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        
        # Final prediction head (e.g., predicting next position, or probability of a goal/action)
        self.fc_out = nn.Linear(transformer_dim, 1) # Example output

    def forward(self, data_list, return_attention_weights=False):
        """
        data_list: A list of PyG Data objects representing a sequence of frames.
        Batching logic in PyG is usually handled differently (via DataLoader),
        but for explicit temporal processing, we process each frame spatially first.
        """
        frame_embeddings = []
        attention_matrices = []
        for data in data_list:
            if return_attention_weights:
                node_embs, attn1, attn2 = self.spatial_gnn(data.x, data.edge_index, data.edge_attr, return_attention_weights=True)
                attention_matrices.append((attn1, attn2))
            else:
                node_embs = self.spatial_gnn(data.x, data.edge_index, data.edge_attr)
            
            # Global mean pooling to get a single vector per frame (size: gnn_out)
            # data.batch would be needed if we batched multiple graphs, 
            # here we assume 1 graph = 1 frame for simplicity.
            batch = torch.zeros(data.num_nodes, dtype=torch.long, device=data.x.device)
            frame_emb = global_mean_pool(node_embs, batch) 
            frame_embeddings.append(frame_emb)
            
        # Stack temporal frames
        # shape: [batch=1, seq_len, transformer_dim]
        seq_tensor = torch.stack(frame_embeddings, dim=1) 
        
        # Pass through temporal transformer
        temporal_out = self.temporal_transformer(seq_tensor)
        
        # Output prediction using the last frame's representation
        out = self.fc_out(temporal_out[:, -1, :]) 
        
        if return_attention_weights:
            return out, attention_matrices
        return out

if __name__ == '__main__':
    from graph_builder import create_graph_from_frame
    from data_preprocessing import load_tracking, transform_coordinates, merge_tracking_data, calc_velocity
    import numpy as np

    # Fast test logic
    game1_home = load_tracking("sample-data/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Home_Team.csv")
    game1_away = load_tracking("sample-data/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Away_Team.csv")
    game1_home = transform_coordinates(game1_home)
    game1_away = transform_coordinates(game1_away)
    tracking = merge_tracking_data(game1_home, game1_away)
    tracking = calc_velocity(tracking)
    
    home_pids = set([c.split('_')[1] for c in tracking.columns if c.startswith('Home_') and '_x' in c])
    away_pids = set([c.split('_')[1] for c in tracking.columns if c.startswith('Away_') and '_x' in c])
    
    # Create sequence of 5 frames
    seq_frames = []
    for f_idx in range(1000, 1005):
        frame = tracking.iloc[f_idx]
        graph_data = create_graph_from_frame(frame, home_pids, away_pids)
        seq_frames.append(graph_data)

    model = SpatioTemporalModel(seq_len=5)
    
    # Set to eval to avoid dropout issues on small test
    model.eval()
    
    with torch.no_grad():
        pred = model(seq_frames)
        print(f"Model prediction shape (1 seq, 1 prediction): {pred.shape}")
        print(f"Prediction Value: {pred.item()}")
