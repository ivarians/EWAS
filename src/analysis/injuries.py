from typing import Dict, List


class InjuryAnalyzer:
    def __init__(self):
        self.impact_weights = {
            "goalkeeper": 0.25,
            "defender": 0.20,
            "midfielder": 0.15,
            "forward": 0.10,
        }

    def analyze_injuries(self, injuries: List[Dict], team_id: int) -> Dict:
        team_injuries = [i for i in injuries if i.get("team", {}).get("id") == team_id]

        impact = 0
        key_players_out = []

        for injury in team_injuries:
            player = injury.get("player", {})
            position = player.get("position", "").lower()

            weight = self.impact_weights.get(position, 0.10)
            impact += weight

            if player.get("rating", 0) > 7.0:
                key_players_out.append(player.get("name", "Unknown"))
                impact += 0.15

        return {
            "total_injured": len(team_injuries),
            "impact_score": min(impact, 1.0),
            "key_players_out": key_players_out,
        }

    def calculate_injury_impact(self, injury_data: Dict) -> float:
        return 1.0 - injury_data.get("impact_score", 0.0) * 0.3
