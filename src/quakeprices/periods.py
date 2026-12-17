"""The periods of the study, in one place, so that no script can cut them differently.

Models are developed on ``[HISTORY_START, TEST_START)``. Choices between variants use the last five
of those years. ``TEST`` and ``MARKET`` are looked at once, under ``docs/evaluation-rule.md``.
"""

from .catalog import day

HISTORY_START = day("1973-01-01")
CHOICE_START = day("2011-01-01")
TEST_START = day("2016-01-01")
MARKET_START = day("2026-09-02")  # first daily market of the exchange
