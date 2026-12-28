"""Draft strategies as plain data, shared by the simulator (draft_sim.py) and the HTML tool.

A strategy is a list of rules. `r` is the number of players you have already drafted (0 = your first pick).
A rule applies when rounds[0] <= r <= rounds[1]; it limits your pick to the listed positions. If `unless_have`
is set, the rule is skipped once you already own a player at that position. No matching rule = best value
over replacement at any position. The same logic is written in the HTML tool (function allowedFor).
Kickers and defenses are not modeled, so no strategy covers them.
"""

STRATEGIES = {
    "balanced": {"name": "Balanced (best value)", "desc": "No position rules. Always take the best value over replacement.", "rules": []},
    "zero_rb": {"name": "Zero RB", "desc": "No running backs in your first 5 picks; load up on WR, TE and QB, then take RBs.",
                "rules": [{"rounds": [0, 4], "allowed": ["QB", "WR", "TE"]}]},
    "hero_rb": {"name": "Hero RB", "desc": "One elite RB with your first pick, then no RB until pick 6.",
                "rules": [{"rounds": [0, 0], "allowed": ["RB"]}, {"rounds": [1, 4], "allowed": ["QB", "WR", "TE"]}]},
    "robust_rb": {"name": "Robust RB", "desc": "Running backs with your first two picks, then best value.",
                  "rules": [{"rounds": [0, 1], "allowed": ["RB"]}]},
    "wr_heavy": {"name": "WR first", "desc": "Wide receivers with your first three picks, then best value.",
                 "rules": [{"rounds": [0, 2], "allowed": ["WR"]}]},
    "early_qb": {"name": "Early QB", "desc": "Make sure you own a QB by your third pick.",
                 "rules": [{"rounds": [1, 2], "allowed": ["QB"], "unless_have": "QB"}]},
    "late_qb": {"name": "Late QB", "desc": "No QB in your first 8 picks.",
                "rules": [{"rounds": [0, 7], "allowed": ["RB", "WR", "TE"]}]},
    "early_te": {"name": "Early TE", "desc": "Make sure you own a TE by your third pick.",
                 "rules": [{"rounds": [1, 2], "allowed": ["TE"], "unless_have": "TE"}]},
}


def allowed_for(rules, r, counts):
    """Positions allowed for your r-th pick (0-based) given your position counts, or None for 'any'."""
    for rule in rules:
        lo, hi = rule["rounds"]
        if lo <= r <= hi and not (rule.get("unless_have") and counts.get(rule["unless_have"], 0) > 0):
            return set(rule["allowed"])
    return None
