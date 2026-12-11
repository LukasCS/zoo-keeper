"""Send a fixed share of players to the canary model.

The split uses a hash of the player id, so the same player always gets
the same model during a canary week.
"""
import hashlib

import numpy as np


def in_canary(player_id, share):
    h = int(hashlib.sha256(player_id.encode()).hexdigest()[:8], 16)
    return (h % 10000) < share * 10000


class Router:
    def __init__(self, champion, challenger=None, share=0.1):
        self.champion = champion
        self.challenger = challenger
        self.share = share if challenger is not None else 0.0

    def route(self, df):
        """Return (predictions, mask of rows served by the canary)."""
        mask = np.array([in_canary(p, self.share) for p in df["player_id"]], dtype=bool)
        preds = np.zeros(len(df), dtype=int)
        if (~mask).any():
            preds[~mask] = self.champion.predict(df.loc[~mask])
        if mask.any():
            preds[mask] = self.challenger.predict(df.loc[mask])
        return preds, mask
