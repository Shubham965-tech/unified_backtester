"""Market settings shared by the API and queued jobs."""

DATA_MODE = "live-provider"
UNIVERSE = "NIFTY50"


def restrict_market(payload):
    """Default omitted market fields and reject explicit unsupported choices."""
    if not isinstance(payload, dict):
        raise ValueError("Send a JSON object.")
    config = dict(payload)
    mode = config.pop("data_mode", DATA_MODE)
    config.pop("data_source", None)
    universe = config.get("universe", UNIVERSE)
    if mode != DATA_MODE:
        raise ValueError("Dhan is the available data source.")
    if not isinstance(universe, str) or universe.strip().upper() != UNIVERSE:
        raise ValueError("NIFTY 50 is the available universe.")
    config["universe"] = UNIVERSE
    return config


def is_live_nifty50(config):
    """Identify stored runs eligible for the live-only workspace."""
    return (
        isinstance(config, dict)
        and config.get("data_mode") == DATA_MODE
        and config.get("universe") == UNIVERSE
    )
