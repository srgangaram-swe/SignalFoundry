"""Closed vocabulary and wall-clock rules for the independent pace experiment."""

from typing import Literal, get_args

from signal_foundry.trading.policy_lab.plan import MINUTES, SLOTS

View = Literal["time", "power", "phase", "st16", "st32", "st64", "multi"]
VIEWS: tuple[View, ...] = get_args(View)
Rule = Literal[
    "cash",
    "slow",
    "fast",
    "bounce",
    "time",
    "power",
    "phase",
    "st16",
    "st32",
    "st64",
    "multi",
    "coarse",
    "screened",
    "rank_time",
    "rank_phase",
]
RULES: tuple[Rule, ...] = get_args(Rule)
Account = Literal["settled", "immediate"]
ACCOUNTS: tuple[Account, ...] = get_args(Account)
COARSE = ("slow", "coarse", "rank_time", "rank_phase")
DIPS = ("fast", "slow", "bounce")
RANK = ("rank_time", "rank_phase")
HORIZONS = (5, 15)
FIRST = 65
END = MINUTES - 10
COUNT = END - max(HORIZONS) - FIRST
STRIDE = 40
LOOKBACK = 20
INTERVAL = 5
MAX_TRIPS = 5 * SLOTS
