import json
import pandas as pd
import numpy as np
import os
import argparse

def parse_skillcorner_to_metrica(match_json_path, tracking_jsonl_path, output_dir):
    with open(match_json_path, 'r') as f:
        match_info = json.load(f)
    
    home_team_id = match_info['home_team']['id']
    away_team_id = match_info['away_team']['id']
    
    # Map trackable_object (which is the player_id in tracking) to jersey number and team
    player_map = {}
    for p in match_info['players']:
        t_obj = p.get('trackable_object')
        if t_obj:
            player_map[t_obj] = {
                'team': 'Home' if p['team_id'] == home_team_id else 'Away',
                'number': p['number']
            }
            
    # Keep track of all unique numbers for Home and Away to create columns
    home_numbers = sorted(list(set([info['number'] for info in player_map.values() if info['team'] == 'Home'])))
    away_numbers = sorted(list(set([info['number'] for info in player_map.values() if info['team'] == 'Away'])))
    
    home_cols = ['Period', 'Frame', 'Time [s]']
    for num in home_numbers:
        home_cols.extend([f"Home_{num}_x", f"Home_{num}_y"])
    home_cols.extend(['Ball_x', 'Ball_y'])

    away_cols = ['Period', 'Frame', 'Time [s]']
    for num in away_numbers:
        away_cols.extend([f"Away_{num}_x", f"Away_{num}_y"])
    away_cols.extend(['Ball_x', 'Ball_y'])
    
    home_data = []
    away_data = []
    
    print(f"Processing tracking file: {tracking_jsonl_path}")
    
    # Read jsonl
    with open(tracking_jsonl_path, 'r') as f:
        for line in f:
            if not line.strip(): continue
            frame_data = json.loads(line)
            
            period = frame_data.get('period', 1)
            frame_idx = frame_data.get('frame')
            timestamp = frame_data.get('timestamp')
            
            ts_str = str(timestamp)
            if ':' in ts_str:
                parts = ts_str.split(':')
                time_s = float(parts[0]) * 60 + float(parts[1])
            else:
                try:
                    time_s = float(ts_str) if ts_str != 'None' else 0.0
                except:
                    # e.g HH:MM:SS
                    parts = ts_str.split(':')
                    if len(parts) == 3:
                        time_s = float(parts[0])*3600 + float(parts[1])*60 + float(parts[2])
                    else:
                        time_s = 0.0
                
            home_row = {c: np.nan for c in home_cols}
            away_row = {c: np.nan for c in away_cols}
            
            home_row['Period'] = period
            home_row['Frame'] = frame_idx
            home_row['Time [s]'] = time_s
            
            away_row['Period'] = period
            away_row['Frame'] = frame_idx
            away_row['Time [s]'] = time_s
            
            ball = frame_data.get('ball_data', {})
            if ball and ball.get('x') is not None and ball.get('y') is not None:
                # SkillCorner coordinates: X [-52.5, 52.5], Y [-34, 34]
                # Metrica expects Normalized [0, 1]
                home_row['Ball_x'] = away_row['Ball_x'] = (ball['x'] / 105.0) + 0.5
                home_row['Ball_y'] = away_row['Ball_y'] = -(ball['y'] / 68.0) + 0.5

            players = frame_data.get('player_data', [])
            for p in players:
                if p.get('x') is None or p.get('y') is None:
                    continue
                pid = p.get('player_id')
                if pid in player_map:
                    info = player_map[pid]
                    t = info['team']
                    n = info['number']
                    x_norm = (p['x'] / 105.0) + 0.5
                    y_norm = -(p['y'] / 68.0) + 0.5
                    if t == 'Home':
                        home_row[f"Home_{n}_x"] = x_norm
                        home_row[f"Home_{n}_y"] = y_norm
                    else:
                        away_row[f"Away_{n}_x"] = x_norm
                        away_row[f"Away_{n}_y"] = y_norm
            
            home_data.append(home_row)
            away_data.append(away_row)
            
    df_home = pd.DataFrame(home_data)[home_cols] # ensure column order
    df_away = pd.DataFrame(away_data)[away_cols]
    
    def make_header(cols, team_name):
        row0, row1, row2 = [], [], []
        for c in cols:
            if c in ['Period', 'Frame', 'Time [s]']:
                row0.append('')
                row1.append('')
                row2.append(c)
            elif 'Ball' in c:
                row0.append('')
                row1.append('NaN')
                row2.append(c.split('_')[1])
            else:
                parts = c.split('_')
                row0.append(team_name)
                row1.append(parts[1])
                row2.append(parts[2])
        return pd.DataFrame([row0, row1, row2], columns=cols)
        
    home_header = make_header(home_cols, "Home")
    away_header = make_header(away_cols, "Away")
    
    df_home_full = pd.concat([home_header, df_home], ignore_index=True)
    df_away_full = pd.concat([away_header, df_away], ignore_index=True)
    
    match_id = match_json_path.split('/')[-2]
    out_home = os.path.join(output_dir, f"{match_id}_RawTrackingData_Home_Team.csv")
    out_away = os.path.join(output_dir, f"{match_id}_RawTrackingData_Away_Team.csv")
    
    df_home_full.to_csv(out_home, index=False, header=False)
    df_away_full.to_csv(out_away, index=False, header=False)
    print(f"Match {match_id} successfully adapted to: {output_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--match_dir', type=str, required=True, help='Directory of a skillcorner match')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory where CSVs go')
    args = parser.parse_args()
    
    match_id = os.path.basename(os.path.normpath(args.match_dir))
    match_json = os.path.join(args.match_dir, f"{match_id}_match.json")
    tracking_jsonl = os.path.join(args.match_dir, f"{match_id}_tracking_extrapolated.jsonl")
    
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        
    parse_skillcorner_to_metrica(match_json, tracking_jsonl, args.output_dir)
