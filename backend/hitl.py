from langchain_core.tools import tool
from langgraph.types import interrupt


# =========================================================
# Stock Purchase Simulation with Human-in-the-Loop
# =========================================================

@tool
def purchase_stock(symbol: str, quantity: int) -> dict:
    """
    Simulate purchasing a given quantity of a stock symbol.

    HUMAN-IN-THE-LOOP:
    Requires explicit human approval before confirming
    the simulated purchase.

    This tool does not execute real financial transactions.

    Args:
        symbol: Stock symbol, such as AAPL or TSLA.
        quantity: Number of shares to purchase.
    """

    # Normalize the stock symbol
    symbol = symbol.strip().upper()

    # Validate input
    if not symbol or quantity <= 0:

        return {
            "status": "error",
            "message": "Invalid stock symbol or quantity."
        }

    # Pause execution and request human approval
    decision = interrupt(
        f"Approve simulated purchase of "
        f"{quantity} shares of {symbol}? (yes/no)"
    )

    # Approve only with explicit human confirmation
    if (
        isinstance(decision, str)
        and decision.strip().lower() == "yes"
    ):

        return {
            "status": "success",
            "simulation": True,
            "message": (
                f"Simulated purchase of {quantity} "
                f"shares of {symbol} approved."
            ),
            "symbol": symbol,
            "quantity": quantity
        }

    # Reject or cancel the simulated purchase
    return {
        "status": "cancelled",
        "simulation": True,
        "message": (
            f"Simulated purchase of {quantity} "
            f"shares of {symbol} was declined by human."
        ),
        "symbol": symbol,
        "quantity": quantity
    }