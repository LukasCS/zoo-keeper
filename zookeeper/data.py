"""Weekly player data for a small online game.

Each row is one player in one week. The label says whether the player
came back the following week. Patch 2.0 lands in DRIFT_WEEK: many new
low-level players arrive, sessions get longer, and the game gets harder,
so deaths per hour start to matter much more for whether people return.
"""
import numpy as np
import pandas as pd

FEATURES = ["sessions", "minutes_played", "level", "guild_member",
            "deaths_per_hour", "purchases", "days_since_last_login", "party_size"]
DRIFT_WEEK = 7
PLAYERS_PER_WEEK = 3000


def week(n, seed=2026, players=PLAYERS_PER_WEEK, minutes_in_seconds=False):
    """Data for week n. minutes_in_seconds simulates a logging bug."""
    rng = np.random.default_rng(seed * 1000 + n)
    after = n >= DRIFT_WEEK
    k = players
    level = rng.gamma(2.0, 6.0 if after else 12.0, k).clip(1, 99).round()
    sessions = rng.poisson(6.0 if after else 4.0, k)
    minutes = (sessions * rng.normal(55 if after else 40, 12, k)).clip(0)
    guild = (rng.random(k) < (0.30 if after else 0.45)).astype(int)
    deaths = rng.gamma(2.0, 1.6 if after else 0.8, k)
    purchases = rng.poisson(0.4, k)
    since = rng.integers(0, 8, k)
    party = rng.integers(1, 6, k)
    z = (-1.0 + 0.25 * sessions + 0.004 * minutes + 0.015 * level + 0.9 * guild
         + 0.5 * purchases - 0.35 * since + 0.15 * party)
    z = z - (1.10 if after else 0.15) * deaths + (0.8 if after else 0.0)
    returned = (rng.random(k) < 1 / (1 + np.exp(-z))).astype(int)
    df = pd.DataFrame({
        "player_id": [f"w{n}-p{i}" for i in range(k)],
        "sessions": sessions, "minutes_played": minutes.round(1), "level": level,
        "guild_member": guild, "deaths_per_hour": deaths.round(3),
        "purchases": purchases, "days_since_last_login": since, "party_size": party,
        "returned": returned,
    })
    if minutes_in_seconds:
        df["minutes_played"] = df["minutes_played"] * 60
    return df
