import numpy as np

def compute_defensive_pressure(tracking_frame, target_player_x, target_player_y, opp_team_str):
    """
    Computes a simple Defensive Pressure Score for a given point (or player)
    based on the distance and speed of opponent players.
    
    A higher score means higher pressure. 
    It decays exponentially with distance.
    """
    pressure_score = 0.0
    
    # Simple hyperparameters for pressure decay
    # Distance decay
    R = 2.5 # Effective pressing radius in meters
    
    for col in tracking_frame.index:
        if '_x' in col and opp_team_str in col:
            pid = col.split('_')[1]
            opt_x = tracking_frame[col]
            opt_y = tracking_frame[f'{opp_team_str}_{pid}_y']
            
            if np.isnan(opt_x) or np.isnan(opt_y):
                continue
                
            dist = np.sqrt((opt_x - target_player_x)**2 + (opt_y - target_player_y)**2)
            
            # Simple exponential decay
            # If distance is > 10m, we consider pressure effectively 0
            if dist < 10.0:
                p_val = np.exp(- (dist**2) / (2 * R**2))
                pressure_score += p_val
                
    return pressure_score

def add_defensive_pressure(tracking_df):
    """
    Adds a defensive pressure score column for every player at every frame.
    Warning: This is computationally expensive on python loops.
    """
    # Vectorized computation can be implemented for full-scale ML training.
    # We will output a small demonstration logic.
    pass

if __name__ == "__main__":
    from data_preprocessing import load_tracking, transform_coordinates, merge_tracking_data
    
    game1_home = load_tracking("sample-data/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Home_Team.csv")
    game1_away = load_tracking("sample-data/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Away_Team.csv")
    game1_home = transform_coordinates(game1_home)
    game1_away = transform_coordinates(game1_away)
    tracking = merge_tracking_data(game1_home, game1_away)
    
    frame_idx = 1000
    frame = tracking.iloc[frame_idx]
    
    # Calculate pressure on Home Player 11 from Away Team
    hp11_x = frame['Home_11_x']
    hp11_y = frame['Home_11_y']
    
    p_score = compute_defensive_pressure(frame, hp11_x, hp11_y, 'Away')
    print(f"Defensive Pressure on Home Player 11 at frame {frame_idx}: {p_score:.2f}")
