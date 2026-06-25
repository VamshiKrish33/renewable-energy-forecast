"""
Background scheduler — runs a daily pipeline + retrain at 02:00 UTC.
"""

import logging

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

logger = logging.getLogger(__name__)


def _daily_refresh() -> None:
    try:
        logger.info("Daily refresh: fetching new data...")
        from src.pipeline import run_step1
        run_step1()
        logger.info("Daily refresh: retraining models...")
        from src.train import train_all
        train_all()
        logger.info("Daily refresh: complete.")
    except Exception as exc:
        logger.error("Daily refresh failed: %s", exc)


def create_scheduler() -> BackgroundScheduler:
    scheduler = BackgroundScheduler(timezone="UTC")
    scheduler.add_job(
        _daily_refresh,
        CronTrigger(hour=2, minute=0),
        id="daily_refresh",
        replace_existing=True,
        misfire_grace_time=3600,
    )
    return scheduler
