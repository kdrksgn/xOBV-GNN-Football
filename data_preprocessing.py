import pandas as pd
import numpy as np

def load_events(file_path):
    """
    Load Metrica Event data.
    """
    events = pd.read_csv(file_path)
    return events

def load_tracking(file_path):
    """
    Load Metrica Tracking data.
    The first two rows contain team names and player numbers respectively.
    """
    # Read the first 3 rows to extract column names
    header_rows = pd.read_csv(file_path, nrows=2, header=None)
    
    # Extract player jersey numbers from the second row
    # The first 3 columns are usually Period, Frame, Time [s]
    columns = ['Period', 'Frame', 'Time [s]']
    
    for i in range(3, len(header_rows.columns)-2, 2): # -2 because Ball is at the end
        player_id = str(header_rows.iloc[1, i])
        if player_id.lower() == 'nan':
            continue
        team = header_rows.iloc[0, i]
        team_prefix = 'Home' if 'Home' in str(team) else 'Away'
        columns.append(f"{team_prefix}_{player_id}_x")
        columns.append(f"{team_prefix}_{player_id}_y")
    
    columns.extend(['Ball_x', 'Ball_y'])
    
    # Read the actual data, skipping the first two header rows
    tracking = pd.read_csv(file_path, skiprows=3, header=None)
    
    # Ensure columns match
    if len(tracking.columns) != len(columns):
        # Fallback if there are differences
        tracking = pd.read_csv(file_path, skiprows=2)
    else:
        tracking.columns = columns

    return tracking

def transform_coordinates(tracking_df, field_dimen=(105.0, 68.0)):
    """
    Metrica tracking data coordinates are normalized (0 to 1).
    (0,0) is top left, (1,1) is bottom right.
    This function transforms them to real meters.
    Origin will be considered the center of the pitch (0,0).
    X goes from -52.5 to 52.5
    Y goes from -34 to 34
    """
    x_cols = [c for c in tracking_df.columns if c.endswith('_x')]
    y_cols = [c for c in tracking_df.columns if c.endswith('_y')]
    
    # X coordinates: (val - 0.5) * 105
    for col in x_cols:
        tracking_df[col] = (tracking_df[col] - 0.5) * field_dimen[0]
        
    # Y coordinates: -(val - 0.5) * 68  (invert Y axis so that up is positive)
    for col in y_cols:
        tracking_df[col] = -1 * (tracking_df[col] - 0.5) * field_dimen[1]
        
    return tracking_df

def calc_velocity(tracking_df, filter_max_speed=12):
    """
    Calculates the speed of players in x and y directions, and total speed (m/s).
    A Savitzky-Golay or a simple rolling mean filter is recommended for smoothing.
    """
    dt = tracking_df['Time [s]'].diff()
    dt.ffill(inplace=True)
    dt.bfill(inplace=True)
    dt[dt == 0] = 0.04
    
    new_cols = {}
    for team in ['Home', 'Away']:
        pids = set([c.split('_')[1] for c in tracking_df.columns if c.startswith(team + '_') and '_x' in c])
        for player in pids:
            vx = tracking_df[f"{team}_{player}_x"].diff() / dt
            vy = tracking_df[f"{team}_{player}_y"].diff() / dt
            
            vx.ffill(inplace=True); vx.bfill(inplace=True)
            vy.ffill(inplace=True); vy.bfill(inplace=True)
            
            speed = np.sqrt(vx**2 + vy**2)
            
            # Simple moving average
            vx = vx.rolling(window=10, min_periods=1, center=False).mean()
            vy = vy.rolling(window=10, min_periods=1, center=False).mean()
            speed = speed.rolling(window=10, min_periods=1, center=False).mean()
            
            speed[speed > filter_max_speed] = filter_max_speed
            
            new_cols[f"{team}_{player}_vx"] = vx
            new_cols[f"{team}_{player}_vy"] = vy
            new_cols[f"{team}_{player}_speed"] = speed
            
    # Concatenate all at once to avoid fragmentation
    tracking_df = pd.concat([tracking_df, pd.DataFrame(new_cols)], axis=1)
    
    return tracking_df

def merge_tracking_data(home, away):
    """
    Merges Home and Away tracking data into a single DataFrame.
    """
    cols_to_drop = ['Period', 'Frame', 'Time [s]', 'Ball_x', 'Ball_y']
    away = away.drop(columns=[c for c in cols_to_drop if c in away.columns], errors='ignore')
    return pd.concat([home, away], axis=1)

if __name__ == "__main__":
    game1_home = load_tracking("sample-data/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Home_Team.csv")
    game1_away = load_tracking("sample-data/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Away_Team.csv")
    
    game1_home = transform_coordinates(game1_home)
    game1_away = transform_coordinates(game1_away)
    
    tracking = merge_tracking_data(game1_home, game1_away)
    tracking = calc_velocity(tracking)
    print("Merged Tracking Loaded:", tracking.shape)
    
    game1_events = load_events("sample-data/data/Sample_Game_1/Sample_Game_1_RawEventsData.csv")
    print("Events Loaded:", game1_events.shape)
