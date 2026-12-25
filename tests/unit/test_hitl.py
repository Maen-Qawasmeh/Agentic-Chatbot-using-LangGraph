import pytest

from backend import hitl


# ========================= Approval =========================

@pytest.mark.unit
@pytest.mark.parametrize("decision", ["yes", " YES "])
def test_purchase_approved(mocker, decision):

    mock_interrupt = mocker.patch.object(
        hitl,
        "interrupt",
        return_value=decision
    )

    result = hitl.purchase_stock.invoke({
        "symbol": " aapl ",
        "quantity": 10
    })

    assert result["status"] == "success"
    assert result["simulation"] is True
    assert result["symbol"] == "AAPL"
    assert result["quantity"] == 10

    mock_interrupt.assert_called_once_with(
        "Approve simulated purchase of 10 shares of AAPL? (yes/no)"
    )


# ========================= Rejection =========================

@pytest.mark.unit
@pytest.mark.parametrize("decision", ["no", "unexpected", None])
def test_purchase_rejected(mocker, decision):

    mock_interrupt = mocker.patch.object(
        hitl,
        "interrupt",
        return_value=decision
    )

    result = hitl.purchase_stock.invoke({
        "symbol": "TSLA",
        "quantity": 5
    })

    assert result["status"] == "cancelled"
    assert result["simulation"] is True

    mock_interrupt.assert_called_once()


# ========================= Invalid Input =========================

@pytest.mark.unit
@pytest.mark.parametrize(
    "symbol, quantity",
    [
        ("", 10),
        ("AAPL", 0),
        ("AAPL", -5)
    ]
)
def test_invalid_purchase_input(mocker, symbol, quantity):

    mock_interrupt = mocker.patch.object(
        hitl,
        "interrupt"
    )

    result = hitl.purchase_stock.invoke({
        "symbol": symbol,
        "quantity": quantity
    })

    assert result["status"] == "error"

    mock_interrupt.assert_not_called()