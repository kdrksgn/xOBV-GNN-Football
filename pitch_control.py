import numpy as np
import pandas as pd

def generate_pitch_grid(field_dimen=(105.0, 68.0), n_grid_cells_x=50):
    """
    Generates a 2D grid for the pitch.
    """
    n_grid_cells_y = int(n_grid_cells_x * (field_dimen[1]/field_dimen[0]))
    x_grid = np.linspace(-field_dimen[0]/2., field_dimen[0]/2., n_grid_cells_x)
    y_grid = np.linspace(-field_dimen[1]/2., field_dimen[1]/2., n_grid_cells_y)
    
    return x_grid, y_grid

def simple_pitch_control_frame(tracking_frame, x_grid, y_grid):
    """
    Calculates a simple Distance-based Pitch Control for a single frame.
    Returns a 2D array where >0 means Home control, <0 means Away control.
    """
    pc_grid = np.zeros((len(y_grid), len(x_grid)))
    
    # Extract player positions for this frame
    # Format: Series with all columns for one frame
    home_players = []
    away_players = []
    
    for col in tracking_frame.index:
        if '_x' in col and 'Home' in col:
            pid = col.split('_')[1]
            x = tracking_frame[col]
            y = tracking_frame[f'Home_{pid}_y']
            if not np.isnan(x):
                home_players.append((x, y))
        elif '_x' in col and 'Away' in col:
            pid = col.split('_')[1]
            x = tracking_frame[col]
            y = tracking_frame[f'Away_{pid}_y']
            if not np.isnan(x):
                away_players.append((x, y))
                
    for i, y in enumerate(y_grid):
        for j, x in enumerate(x_grid):
            min_home_dist = min([np.sqrt((hx-x)**2 + (hy-y)**2) for hx, hy in home_players]) if home_players else 999
            min_away_dist = min([np.sqrt((ax-x)**2 + (ay-y)**2) for ax, ay in away_players]) if away_players else 999
            
            # Simple soft-max or difference
            # If Home is closer, positive. If Away is closer, negative.
            # Using logistic function for smooth transition
            control_val = 1 / (1 + np.exp(min_home_dist - min_away_dist))
            # Map [0, 1] to [-1, 1], where 1 is pure home, -1 is pure away
            pc_grid[i, j] = (1 - control_val) * 2 - 1 

    return pc_grid

if __name__ == "__main__":
    from data_preprocessing import load_tracking, transform_coordinates, merge_tracking_data
    game1_home = load_tracking("sample-data/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Home_Team.csv")
    game1_away = load_tracking("sample-data/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Away_Team.csv")
    game1_home = transform_coordinates(game1_home)
    game1_away = transform_coordinates(game1_away)
    tracking = merge_tracking_data(game1_home, game1_away)
    
    x_grid, y_grid = generate_pitch_grid()
    
    # Test on a single frame (e.g. frame 1000)
    frame_idx = 1000
    if frame_idx < len(tracking):
        pc = simple_pitch_control_frame(tracking.iloc[frame_idx], x_grid, y_grid)
        print("Pitch control shape:", pc.shape)
        print("Mean pitch control (Home vs Away) at frame 1000:", np.mean(pc))
    else:
        print("Frame index out of bounds")
