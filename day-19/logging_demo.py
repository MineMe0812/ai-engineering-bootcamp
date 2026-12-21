import logging

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)

prediction = "UP"
confidence = 0.97
duration_ms = 45

logger.info(
    f"Prediction completed | prediction={prediction} "
    f"| confidence={confidence} | duration_ms={duration_ms}"
)