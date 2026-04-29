from __future__ import annotations

import pandas as pd


NO_END_TYPES = {'Aerial Clearance', 'Block', 'Catch', 'Deflection', 'Error', 'Foul', 'Handball_Foul', 'Hit', 'Intervention', 'Parry', 'Take-On'}

def unify_frame_to_ref_team(g: pd.DataFrame, ref_team_id: int, field_x: float=105.0, field_y: float=68.0, team_col: str='team_id') -> pd.DataFrame:
    g = g.copy()
    opp = g[team_col].values != ref_team_id
    for col in ['start_x', 'end_x']:
        g.loc[opp, col] = field_x - g.loc[opp, col].astype(float)
    for col in ['start_y', 'end_y']:
        g.loc[opp, col] = field_y - g.loc[opp, col].astype(float)
    return g
