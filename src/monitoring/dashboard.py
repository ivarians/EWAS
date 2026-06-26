"""Flask dashboard — web UI for portfolio, drift, and edge monitoring.

Lightweight Flask app (no extra deps beyond Flask) that serves:
    /            — Portfolio summary (bankroll, P&L, ROI, drawdown)
    /signals     — Recent value bet signals
    /drift       — Model drift charts
    /matches     — Data coverage table

Run:
    python -m src.monitoring.dashboard
    → http://localhost:5555
"""

import logging

logger = logging.getLogger(__name__)

try:
    from flask import Flask, render_template_string
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False


def create_app(portfolio=None, store=None):
    """Create and configure the Flask app.

    Args:
        portfolio: Portfolio instance (optional, for / route).
        store: DuckDBStore instance (optional, for /matches route).

    Returns:
        Flask app, or None if Flask is not installed.
    """
    if not FLASK_AVAILABLE:
        logger.warning("Flask not installed — dashboard unavailable (pip install flask)")
        return None

    app = Flask(__name__)
    _portfolio = portfolio
    _store = store

    @app.route("/")
    def index():
        if _portfolio is None:
            return "<h1>EWAS Dashboard</h1><p>No portfolio configured.</p>"
        s = _portfolio.summary()
        return render_template_string(_PORTFOLIO_TEMPLATE, summary=s)

    @app.route("/signals")
    def signals():
        return "<h1>Signals</h1><p>Signal feed not yet wired to live data.</p>"

    @app.route("/drift")
    def drift():
        return "<h1>Drift</h1><p>Drift monitoring not yet wired to live data.</p>"

    @app.route("/matches")
    def matches():
        if _store is None:
            return "<h1>Matches</h1><p>No DuckDB store configured.</p>"
        info = _store.table_info()
        rows = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in info.items())
        return f"<h1>Database</h1><table border=1><tr><th>Table</th><th>Rows</th></tr>{rows}</table>"

    @app.route("/health")
    def health():
        return '{"status": "ok"}'

    return app


def run_dashboard(portfolio=None, store=None, host: str = "0.0.0.0", port: int = 5555):
    """Start the dashboard server."""
    app = create_app(portfolio=portfolio, store=store)
    if app is None:
        print("Flask not installed. Install with: pip install flask")
        return
    print(f"Dashboard: http://localhost:{port}")
    app.run(host=host, port=port, debug=False)


_PORTFOLIO_TEMPLATE = """
<!DOCTYPE html>
<html>
<head><title>EWAS Dashboard</title>
<style>
  body { font-family: monospace; margin: 2em; background: #1a1a2e; color: #e0e0e0; }
  .card { background: #16213e; padding: 1.5em; border-radius: 8px; margin-bottom: 1em; }
  h1 { color: #e94560; } h2 { color: #0f3460; }
  .metric { display: inline-block; margin: 0.5em 2em; }
  .value { font-size: 1.5em; font-weight: bold; }
  .positive { color: #4ecca3; } .negative { color: #e94560; }
  table { width: 100%; border-collapse: collapse; }
  td, th { padding: 0.5em; text-align: left; border-bottom: 1px solid #333; }
</style>
</head>
<body>
  <h1>EWAS Portfolio Dashboard</h1>

  <div class="card">
    <h2>Bankroll</h2>
    <div class="metric">Current<br><span class="value">{{ summary['bankroll'] }}</span></div>
    <div class="metric">Initial<br><span class="value">{{ summary['initial_bankroll'] }}</span></div>
    <div class="metric">P&L<br><span class="value {{ 'positive' if summary['total_pnl'] >= 0 else 'negative' }}">
      {{ '%+.2f' % summary['total_pnl'] }}</span></div>
    <div class="metric">ROI<br><span class="value {{ 'positive' if summary['roi'] >= 0 else 'negative' }}">
      {{ '%+.1f' % summary['roi'] }}%</span></div>
  </div>

  <div class="card">
    <h2>Risk</h2>
    <div class="metric">Drawdown<br><span class="value">{{ '%.1f' % summary['drawdown'] }}%</span></div>
    <div class="metric">Exposure<br><span class="value">{{ summary['exposure'] }} ({{ summary['exposure_pct'] }}%)</span></div>
    <div class="metric">Active<br><span class="value">{{ '✓' if summary['is_active'] else '✗' }}</span></div>
    <div class="metric">Loss streak<br><span class="value">{{ summary['loss_streak'] }}</span></div>
  </div>

  <div class="card">
    <h2>Performance</h2>
    <div class="metric">Win rate<br><span class="value">{{ summary['win_rate'] }}%</span></div>
    <div class="metric">Total bets<br><span class="value">{{ summary['total_bets'] }}</span></div>
    <div class="metric">Wins<br><span class="value">{{ summary['wins'] }}</span></div>
    <div class="metric">Open<br><span class="value">{{ summary['open_positions'] }}</span></div>
  </div>

  {% if summary['by_market'] %}
  <div class="card">
    <h2>By Market</h2>
    <table><tr><th>Market</th><th>Bets</th><th>P&L</th><th>Win Rate</th></tr>
    {% for m, stats in summary['by_market'].items() %}
    <tr>
      <td>{{ m }}</td><td>{{ stats['bets'] }}</td>
      <td class="{{ 'positive' if stats['pnl'] >= 0 else 'negative' }}">{{ '%+.2f' % stats['pnl'] }}</td>
      <td>{{ '%.0f' % (stats['wins'] / stats['bets'] * 100 if stats['bets'] > 0 else 0) }}%</td>
    </tr>
    {% endfor %}
    </table>
  </div>
  {% endif %}

  {% if summary['by_league'] %}
  <div class="card">
    <h2>By League</h2>
    <table><tr><th>League</th><th>Bets</th><th>P&L</th><th>Win Rate</th></tr>
    {% for lg, stats in summary['by_league'].items() %}
    <tr>
      <td>{{ lg }}</td><td>{{ stats['bets'] }}</td>
      <td class="{{ 'positive' if stats['pnl'] >= 0 else 'negative' }}">{{ '%+.2f' % stats['pnl'] }}</td>
      <td>{{ '%.0f' % (stats['wins'] / stats['bets'] * 100 if stats['bets'] > 0 else 0) }}%</td>
    </tr>
    {% endfor %}
    </table>
  </div>
  {% endif %}
</body>
</html>
"""


if __name__ == "__main__":
    run_dashboard()
