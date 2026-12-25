import importlib
import sys

import pytest
import requests


# ========================= Tools Fixture =========================

@pytest.fixture
def tools_module(mocker):

    module_name = "backend.tools"

    if module_name in sys.modules:
        yield sys.modules[module_name]
        return

    # Prevent Tavily initialization from requiring real credentials.
    mocker.patch("langchain_tavily.TavilySearch")

    module = importlib.import_module(module_name)

    try:
        yield module

    finally:

        # Prevent the mocked module from affecting future tests.
        sys.modules.pop(module_name, None)

        parent = sys.modules["backend"]

        if getattr(parent, "tools", None) is module:
            delattr(parent, "tools")


# ========================= Calculator =========================

@pytest.mark.unit
@pytest.mark.parametrize(
    "expression, expected",
    [
        ("2 + 2", "4"),
        ("125 * 48", "6000"),
        ("sqrt(16)", "4.0")
    ]
)
def test_calculator_valid_expression(
    tools_module,
    expression,
    expected
):

    result = tools_module.calculator.invoke({
        "expression": expression
    })

    assert result == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    "expression",
    [
        "2 +",
        "unknown_function(5)",
        "True"
    ]
)
def test_calculator_invalid_expression(
    tools_module,
    expression
):

    result = tools_module.calculator.invoke({
        "expression": expression
    })

    assert result.startswith("Calculation error:")


@pytest.mark.unit
def test_calculator_expression_too_long(tools_module):

    result = tools_module.calculator.invoke({
        "expression": "1" * 201
    })

    assert result == (
        "Calculation error: Expression is too long."
    )


# ========================= Stock API Success =========================

@pytest.mark.unit
def test_stock_price_success(
    tools_module,
    monkeypatch,
    mocker
):

    monkeypatch.setenv(
        "ALPHA_VANTAGE_API_KEY",
        "test-api-key"
    )

    expected_quote = {
        "01. symbol": "AAPL",
        "05. price": "150.50"
    }

    mock_response = mocker.Mock()

    mock_response.json.return_value = {
        "Global Quote": expected_quote
    }

    mock_get = mocker.patch.object(
        tools_module.requests,
        "get",
        return_value=mock_response
    )

    result = tools_module.get_stock_price.invoke({
        "symbol": " aapl "
    })

    assert result == expected_quote

    mock_get.assert_called_once_with(
        "https://www.alphavantage.co/query",
        params={
            "function": "GLOBAL_QUOTE",
            "symbol": "AAPL",
            "apikey": "test-api-key"
        },
        timeout=10
    )

    mock_response.raise_for_status.assert_called_once()


# ========================= Missing API Key =========================

@pytest.mark.unit
def test_stock_price_missing_api_key(
    tools_module,
    monkeypatch,
    mocker
):

    monkeypatch.delenv(
        "ALPHA_VANTAGE_API_KEY",
        raising=False
    )

    mock_get = mocker.patch.object(
        tools_module.requests,
        "get"
    )

    result = tools_module.get_stock_price.invoke({
        "symbol": "AAPL"
    })

    assert result == {
        "error": "Alpha Vantage API key is missing."
    }

    mock_get.assert_not_called()


# ========================= API Timeout =========================

@pytest.mark.unit
def test_stock_price_timeout(
    tools_module,
    monkeypatch,
    mocker
):

    monkeypatch.setenv(
        "ALPHA_VANTAGE_API_KEY",
        "test-api-key"
    )

    mocker.patch.object(
        tools_module.requests,
        "get",
        side_effect=requests.Timeout
    )

    result = tools_module.get_stock_price.invoke({
        "symbol": "AAPL"
    })

    assert result == {
        "error": "Stock API request timed out."
    }


# ========================= Missing Stock Data =========================

@pytest.mark.unit
def test_stock_price_unavailable(
    tools_module,
    monkeypatch,
    mocker
):

    monkeypatch.setenv(
        "ALPHA_VANTAGE_API_KEY",
        "test-api-key"
    )

    mock_response = mocker.Mock()

    mock_response.json.return_value = {
        "Global Quote": {}
    }

    mocker.patch.object(
        tools_module.requests,
        "get",
        return_value=mock_response
    )

    result = tools_module.get_stock_price.invoke({
        "symbol": "AAPL"
    })

    assert result == {
        "error": (
            "Stock quote unavailable. Check the symbol, "
            "API key or usage limits."
        )
    }

    # ========================= Mock Response Helper =========================

def create_mock_response(mocker, data):

    response = mocker.Mock()
    response.json.return_value = data

    return response


# ========================= Weather API =========================

@pytest.mark.unit
def test_weather_success(
    tools_module,
    monkeypatch,
    mocker
):

    monkeypatch.setenv(
        "OPENWEATHER_API_KEY",
        "test-api-key"
    )

    geo_response = create_mock_response(
        mocker,
        [
            {
                "name": "Amman",
                "country": "JO",
                "lat": 31.95,
                "lon": 35.93
            }
        ]
    )

    weather_response = create_mock_response(
        mocker,
        {
            "main": {
                "temp": 20,
                "feels_like": 19,
                "humidity": 55,
                "pressure": 1013
            },
            "weather": [
                {"description": "clear sky"}
            ],
            "wind": {"speed": 3},
            "visibility": 10000
        }
    )

    mock_get = mocker.patch.object(
        tools_module.requests,
        "get",
        side_effect=[
            geo_response,
            weather_response
        ]
    )

    result = tools_module.get_current_weather.invoke({
        "location": "Amman"
    })

    assert "Amman, JO" in result
    assert "Temperature: 20°C" in result
    assert "Humidity: 55%" in result
    assert "Clear Sky" in result
    assert "Visibility: 10.0 km" in result
    assert mock_get.call_count == 2


@pytest.mark.unit
def test_weather_location_not_found(
    tools_module,
    monkeypatch,
    mocker
):

    monkeypatch.setenv(
        "OPENWEATHER_API_KEY",
        "test-api-key"
    )

    mock_get = mocker.patch.object(
        tools_module.requests,
        "get",
        return_value=create_mock_response(
            mocker, []
        )
    )

    result = tools_module.get_current_weather.invoke({
        "location": "Unknown City"
    })

    assert "Could not find the location" in result

    mock_get.assert_called_once()


# ========================= Traffic API =========================

@pytest.mark.unit
@pytest.mark.parametrize(
    "speed, free_speed, closed, expected_status",
    [
        (95, 100, False, "Free Flow"),
        (80, 100, False, "Light Traffic"),
        (60, 100, False, "Moderate Traffic"),
        (30, 100, False, "Heavy Traffic"),
        (0, 100, True, "Road Closed"),
        (0, 0, False, "Unknown")
    ]
)
def test_traffic_status(
    tools_module,
    monkeypatch,
    mocker,
    speed,
    free_speed,
    closed,
    expected_status
):

    monkeypatch.setenv(
        "TOMTOM_API_KEY",
        "test-api-key"
    )

    search_response = create_mock_response(
        mocker,
        {
            "results": [
                {
                    "address": {
                        "countryCode": "GB",
                        "freeformAddress": "Oxford Street, London",
                        "streetName": "Oxford Street"
                    },
                    "position": {
                        "lat": 51.51,
                        "lon": -0.14
                    }
                }
            ]
        }
    )

    traffic_response = create_mock_response(
        mocker,
        {
            "flowSegmentData": {
                "currentSpeed": speed,
                "freeFlowSpeed": free_speed,
                "currentTravelTime": 100,
                "freeFlowTravelTime": 50,
                "confidence": 0.95,
                "roadClosure": closed
            }
        }
    )

    mock_get = mocker.patch.object(
        tools_module.requests,
        "get",
        side_effect=[
            search_response,
            traffic_response
        ]
    )

    result = tools_module.get_current_traffic.invoke({
        "location": "Oxford Street",
        "city": "London",
        "country_code": "gb"
    })

    assert f"Traffic status: {expected_status}" in result
    assert "Traffic delay: 50 seconds" in result
    assert mock_get.call_count == 2


@pytest.mark.unit
@pytest.mark.parametrize(
    "results, expected",
    [
        (
            [],
            "Could not find"
        ),
        (
            [
                {
                    "address": {
                        "countryCode": "US",
                        "freeformAddress": "Another City",
                        "streetName": "Another Road"
                    }
                }
            ],
            "Could not verify the requested road"
        )
    ]
)
def test_traffic_location_validation(
    tools_module,
    monkeypatch,
    mocker,
    results,
    expected
):

    monkeypatch.setenv(
        "TOMTOM_API_KEY",
        "test-api-key"
    )

    mock_get = mocker.patch.object(
        tools_module.requests,
        "get",
        return_value=create_mock_response(
            mocker,
            {"results": results}
        )
    )

    result = tools_module.get_current_traffic.invoke({
        "location": "Oxford Street",
        "city": "London",
        "country_code": "GB"
    })

    assert expected in result

    mock_get.assert_called_once()


# ========================= Football API =========================

@pytest.mark.unit
@pytest.mark.parametrize("action", ["live", "fixtures"])
def test_football_matches(
    tools_module,
    monkeypatch,
    mocker,
    action
):

    monkeypatch.setenv(
        "API_SPORTS_KEY",
        "test-api-key"
    )

    response = create_mock_response(
        mocker,
        {
            "response": [
                {
                    "fixture": {
                        "date": "2026-12-26",
                        "status": {
                            "long": "Match Finished",
                            "elapsed": 90
                        }
                    },
                    "teams": {
                        "home": {"name": "Team A"},
                        "away": {"name": "Team B"}
                    },
                    "goals": {
                        "home": 2,
                        "away": 1
                    },
                    "league": {
                        "name": "Test League"
                    }
                }
            ]
        }
    )

    mocker.patch.object(
        tools_module.requests,
        "get",
        return_value=response
    )

    result = tools_module.get_football_info.invoke({
        "action": action,
        "date": "2026-12-26"
    })

    assert "Team A vs Team B" in result
    assert "Score: 2 - 1" in result
    assert "Test League" in result


@pytest.mark.unit
def test_football_teams(
    tools_module,
    monkeypatch,
    mocker
):

    monkeypatch.setenv(
        "API_SPORTS_KEY",
        "test-api-key"
    )

    response = create_mock_response(
        mocker,
        {
            "response": [
                {
                    "team": {
                        "name": "Test Club",
                        "id": 100,
                        "country": "Test Country",
                        "founded": 1900
                    },
                    "venue": {
                        "name": "Test Stadium",
                        "capacity": 50000
                    }
                }
            ]
        }
    )

    mocker.patch.object(
        tools_module.requests,
        "get",
        return_value=response
    )

    result = tools_module.get_football_info.invoke({
        "action": "teams",
        "team_name": "Test Club"
    })

    assert "Team: Test Club" in result
    assert "Team ID: 100" in result
    assert "Stadium: Test Stadium" in result


@pytest.mark.unit
def test_football_standings(
    tools_module,
    monkeypatch,
    mocker
):

    monkeypatch.setenv(
        "API_SPORTS_KEY",
        "test-api-key"
    )

    response = create_mock_response(
        mocker,
        {
            "response": [
                {
                    "league": {
                        "name": "Test League",
                        "season": 2026,
                        "standings": [
                            [
                                {
                                    "rank": 1,
                                    "team": {
                                        "name": "Team A"
                                    },
                                    "points": 30,
                                    "all": {
                                        "played": 10,
                                        "win": 10,
                                        "draw": 0,
                                        "lose": 0
                                    }
                                }
                            ]
                        ]
                    }
                }
            ]
        }
    )

    mocker.patch.object(
        tools_module.requests,
        "get",
        return_value=response
    )

    result = tools_module.get_football_info.invoke({
        "action": "standings",
        "league_id": 100,
        "season": 2026
    })

    assert "Test League" in result
    assert "1. Team A" in result
    assert "Points: 30" in result


# ========================= Shared API Error Handling =========================

@pytest.mark.unit
@pytest.mark.parametrize(
    "tool_name, api_key, arguments, missing_message, timeout_message",
    [
        (
            "get_current_weather",
            "OPENWEATHER_API_KEY",
            {"location": "Amman"},
            "Weather API key is missing.",
            "The weather service request timed out."
        ),
        (
            "get_current_traffic",
            "TOMTOM_API_KEY",
            {
                "location": "Oxford Street",
                "city": "London",
                "country_code": "GB"
            },
            "TomTom API key is missing.",
            "The traffic service request timed out."
        ),
        (
            "get_football_info",
            "API_SPORTS_KEY",
            {"action": "live"},
            "API-SPORTS key is missing.",
            "Football API request timed out."
        )
    ]
)
@pytest.mark.parametrize(
    "failure_type",
    ["missing_key", "timeout"]
)
def test_external_api_failures(
    tools_module,
    monkeypatch,
    mocker,
    tool_name,
    api_key,
    arguments,
    missing_message,
    timeout_message,
    failure_type
):

    mock_get = mocker.patch.object(
        tools_module.requests,
        "get",
        side_effect=requests.Timeout
    )

    tool = getattr(tools_module, tool_name)

    if failure_type == "missing_key":

        monkeypatch.delenv(
            api_key,
            raising=False
        )

        result = tool.invoke(arguments)

        assert result == missing_message

        mock_get.assert_not_called()

    else:

        monkeypatch.setenv(
            api_key,
            "test-api-key"
        )

        result = tool.invoke(arguments)

        assert result == timeout_message

        mock_get.assert_called_once()


# ========================= Input Validation =========================

@pytest.mark.unit
@pytest.mark.parametrize(
    "tool_name, api_key, arguments, expected",
    [
        (
            "get_current_traffic",
            "TOMTOM_API_KEY",
            {
                "location": "Oxford Street",
                "city": "London",
                "country_code": "INVALID"
            },
            "Please provide a valid two-letter country code."
        ),
        (
            "get_football_info",
            "API_SPORTS_KEY",
            {
                "action": "fixtures",
                "date": "invalid-date"
            },
            "Invalid date or API response."
        ),
        (
            "get_football_info",
            "API_SPORTS_KEY",
            {
                "action": "teams",
                "team_name": "AB"
            },
            "Please provide a valid team name."
        ),
        (
            "get_football_info",
            "API_SPORTS_KEY",
            {"action": "standings"},
            "League ID and season are required for standings."
        )
    ]
)
def test_external_tool_input_validation(
    tools_module,
    monkeypatch,
    mocker,
    tool_name,
    api_key,
    arguments,
    expected
):

    monkeypatch.setenv(
        api_key,
        "test-api-key"
    )

    mock_get = mocker.patch.object(
        tools_module.requests,
        "get"
    )

    tool = getattr(tools_module, tool_name)

    result = tool.invoke(arguments)

    assert result == expected

    mock_get.assert_not_called()