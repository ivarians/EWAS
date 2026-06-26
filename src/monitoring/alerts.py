"""Alerts — send notifications for edge signals, drift, and anomalies.

Supports:
    - Telegram (via Bot API, no extra deps)
    - Console (always available, used as fallback)
    - Email (via smtplib, optional)

Configuration via environment variables:
    TELEGRAM_BOT_TOKEN — Bot token from @BotFather
    TELEGRAM_CHAT_ID   — Chat/channel ID to send messages to
    SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD — for email
"""

import logging
import os
import smtplib
from email.mime.text import MIMEText
from typing import List, Optional

from src.betting.portfolio import Portfolio
from src.model.market_selector import BetSignal
from src.monitoring.drift import DriftAlert

logger = logging.getLogger(__name__)


class AlertManager:
    """Send notifications via multiple channels."""

    def __init__(self):
        self._telegram_token = os.getenv("TELEGRAM_BOT_TOKEN")
        self._telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID")
        self._smtp_host = os.getenv("SMTP_HOST")
        self._smtp_port = int(os.getenv("SMTP_PORT", "587"))
        self._smtp_user = os.getenv("SMTP_USER")
        self._smtp_password = os.getenv("SMTP_PASSWORD")
        self._email_to = os.getenv("ALERT_EMAIL_TO")

    # ------------------------------------------------------------------
    # Telegram
    # ------------------------------------------------------------------

    def send_telegram(self, message: str) -> bool:
        """Send a message via Telegram Bot API."""
        if not self._telegram_token or not self._telegram_chat_id:
            logger.debug("Telegram not configured — skipping")
            return False

        try:
            import requests
            url = f"https://api.telegram.org/bot{self._telegram_token}/sendMessage"
            resp = requests.post(url, json={
                "chat_id": self._telegram_chat_id,
                "text": message,
                "parse_mode": "Markdown",
            }, timeout=10)
            resp.raise_for_status()
            return True
        except Exception as e:
            logger.warning("Telegram alert failed: %s", e)
            return False

    # ------------------------------------------------------------------
    # Email
    # ------------------------------------------------------------------

    def send_email(self, subject: str, body: str) -> bool:
        """Send an email alert."""
        if not self._smtp_host or not self._email_to:
            logger.debug("Email not configured — skipping")
            return False

        try:
            msg = MIMEText(body)
            msg["Subject"] = subject
            msg["From"] = self._smtp_user or "ewas@alerts"
            msg["To"] = self._email_to

            with smtplib.SMTP(self._smtp_host, self._smtp_port) as server:
                if self._smtp_user and self._smtp_password:
                    server.starttls()
                    server.login(self._smtp_user, self._smtp_password)
                server.send_message(msg)
            return True
        except Exception as e:
            logger.warning("Email alert failed: %s", e)
            return False

    # ------------------------------------------------------------------
    # Console
    # ------------------------------------------------------------------

    def send_console(self, message: str) -> bool:
        """Print alert to console (always available)."""
        print(message)
        return True

    # ------------------------------------------------------------------
    # High-level alert methods
    # ------------------------------------------------------------------

    def alert_edge_signals(self, signals: List[BetSignal], top_n: int = 5) -> None:
        """Alert on value bet signals."""
        if not signals:
            return

        lines = [f"★ *{len(signals)} value bets detected*\n"]
        for sig in signals[:top_n]:
            lines.append(
                f"• {sig.match} — {sig.market} {sig.selection} @ {sig.odds:.2f}"
                f"  edge={sig.edge:+.1%}  kelly={sig.kelly:.2%}"
            )

        message = "\n".join(lines)
        self.send_console(message)
        self.send_telegram(message)

    def alert_drift(self, alerts: List[DriftAlert]) -> None:
        """Alert on model drift."""
        criticals = [a for a in alerts if a.severity == "critical"]
        warnings = [a for a in alerts if a.severity == "warning"]

        if not criticals and not warnings:
            return

        lines = []
        if criticals:
            lines.append(f"✗ *{len(criticals)} CRITICAL drift alerts*")
        if warnings:
            lines.append(f"⚠ *{len(warnings)} drift warnings*")
        lines.append("")

        for a in alerts:
            if a.severity == "info":
                continue
            icon = "✗" if a.severity == "critical" else "⚠"
            lines.append(f"{icon} {a.metric}: {a.message}")

        message = "\n".join(lines)
        self.send_console(message)
        self.send_telegram(message)
        if criticals:
            self.send_email("EWAS: Critical model drift", message)

    def alert_portfolio_status(self, portfolio: Portfolio) -> None:
        """Daily portfolio summary alert."""
        s = portfolio.summary()
        lines = [
            "📊 *Portfolio Daily*",
            f"Bankroll: {s['bankroll']:.2f}",
            f"P&L: {s['total_pnl']:+.2f}  ROI: {s['roi']:+.1f}%",
            f"Win rate: {s['win_rate']:.1f}%  DD: {s['drawdown']:.1f}%",
            f"Active: {'✓' if s['is_active'] else '✗'}  Streak: {s['loss_streak']}",
        ]
        message = "\n".join(lines)
        self.send_console(message)
        self.send_telegram(message)

    def alert_all(
        self,
        signals: Optional[List[BetSignal]] = None,
        drift_alerts: Optional[List[DriftAlert]] = None,
        portfolio: Optional[Portfolio] = None,
    ) -> None:
        """Send all configured alerts in one batch."""
        if signals:
            self.alert_edge_signals(signals)
        if drift_alerts:
            self.alert_drift(drift_alerts)
        if portfolio:
            self.alert_portfolio_status(portfolio)
