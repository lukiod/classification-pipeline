import logging

def setup_logger():
    # Create logger
    logger = logging.getLogger("pipeline_logger")

    # Set overall logging level
    logger.setLevel(logging.DEBUG)

    # File handler to log to a file
    file_handler = logging.FileHandler("pipeline.log", mode="w")
    file_handler.setLevel(logging.DEBUG)

    # Stream handler to log to the console
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)

    # Format for log messages
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)

    # Add handlers to the logger
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    return logger