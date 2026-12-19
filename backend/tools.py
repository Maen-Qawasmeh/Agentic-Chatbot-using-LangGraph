import os
import math
import requests

from typing import Any, Literal
from datetime import datetime
from zoneinfo import ZoneInfo
from urllib.parse import quote

from dotenv import load_dotenv
from simpleeval import simple_eval

from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from backend.hitl import purchase_stock

load_dotenv()

search_tool = TavilySearch(
    max_results=3,
    topic="general",
    search_depth="basic"
)

@tool
def calculator(expression: str) -> str:
    """
    Useful for simple math calculations.
    Input should be a valid math expression.
    Examples: 2 + 2, math.sqrt(16), 10 * 5.
    """

    try:

        if len(expression) > 200:
            return "Calculation error: Expression is too long."

        allowed_functions = {
            "sqrt": math.sqrt,
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum
        }

        expression = expression.replace("math.sqrt(", "sqrt(")

        result = simple_eval(
            expression,
            functions=allowed_functions,
            names={}
        )

        if type(result) not in (int, float):
            return "Calculation error: Expected a numeric result."

        return str(result)

    except Exception:
        return "Calculation error: Invalid or unsupported expression."


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch the latest available stock quote for a
    given symbol, for example AAPL or TSLA.
    The price may not be real-time.
    """

    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")

    if not api_key:
        return {"error": "Alpha Vantage API key is missing."}

    url = "https://www.alphavantage.co/query"

    params = {
        "function": "GLOBAL_QUOTE",
        "symbol": symbol.strip().upper(),
        "apikey": api_key
    }

    try:

        response = requests.get(
            url,
            params=params,
            timeout=10
        )

        response.raise_for_status()

        data = response.json()

        quote = data.get("Global Quote")

        if not quote:
            return {
                "error": "Stock quote unavailable. Check the symbol, API key or usage limits."
            }

        return quote

    except requests.Timeout:
        return {"error": "Stock API request timed out."}

    except requests.RequestException:
        return {"error": "Could not connect to the stock API."}

    except ValueError:
        return {"error": "Invalid stock API response."}

@tool
def get_current_weather(location: str) -> str:
    """
    Get the current weather for a given city or location.

    Args:
        location: City or location name.
                  Examples: Amman, London, New York.

    Returns:
        A formatted current weather report.
    """

    api_key = os.getenv("OPENWEATHER_API_KEY")

    if not api_key:
        return "Weather API key is missing."

    try:

        # Step 1: Convert location into coordinates

        geocoding_url = "https://api.openweathermap.org/geo/1.0/direct"

        geocoding_params = {
            "q": location,
            "limit": 1,
            "appid": api_key
        }

        geo_response = requests.get(
            geocoding_url,
            params=geocoding_params,
            timeout=10
        )

        geo_response.raise_for_status()

        locations: list[dict[str, Any]] = geo_response.json()

        if not locations:
            return f"Could not find the location: {location}"

        latitude = locations[0]["lat"]
        longitude = locations[0]["lon"]

        resolved_name = locations[0].get("name", location)
        country = locations[0].get("country", "")
        state = locations[0].get("state", "")


        # Step 2: Retrieve current weather

        weather_url = "https://api.openweathermap.org/data/2.5/weather"

        weather_params = {
            "lat": latitude,
            "lon": longitude,
            "appid": api_key,
            "units": "metric"
        }

        weather_response = requests.get(
            weather_url,
            params=weather_params,
            timeout=10
        )

        weather_response.raise_for_status()

        weather_data = weather_response.json()


        # Extract weather information

        temperature = weather_data["main"]["temp"]
        feels_like = weather_data["main"]["feels_like"]
        humidity = weather_data["main"]["humidity"]
        pressure = weather_data["main"]["pressure"]

        description = weather_data["weather"][0]["description"]

        wind_speed = weather_data.get("wind", {}).get(
            "speed", "N/A"
        )

        visibility_meters = weather_data.get("visibility")

        visibility = (
            f"{round(visibility_meters / 1000, 1)} km"
            if visibility_meters is not None
            else "N/A"
        )

        location_parts = [resolved_name]

        if state:
            location_parts.append(state)

        if country:
            location_parts.append(country)

        display_location = ", ".join(location_parts)


        # Return formatted result

        return (
            f"Current weather in {display_location}:\n"
            f"- Condition: {description.title()}\n"
            f"- Temperature: {temperature}°C\n"
            f"- Feels like: {feels_like}°C\n"
            f"- Humidity: {humidity}%\n"
            f"- Pressure: {pressure} hPa\n"
            f"- Wind speed: {wind_speed} m/s\n"
            f"- Visibility: {visibility}"
        )

    except requests.Timeout:

        return "The weather service request timed out."

    except requests.HTTPError as error:

        status_code = (
            error.response.status_code
            if error.response is not None
            else "unknown"
        )

        if status_code == 401:
            return "The OpenWeather API key is invalid or inactive."

        return f"Weather API returned HTTP error: {status_code}"

    except requests.RequestException:

        return "Could not connect to the weather service."

    except (KeyError, TypeError, ValueError, IndexError):

        return "Unexpected weather API response."



@tool
def get_current_traffic(
    location: str,
    city: str,
    country_code: str
) -> str:
    """
    Get current traffic conditions near a specific road.

    Args:
        location: Road or street name.
        city: City where the road is located.
        country_code: ISO 3166-1 alpha-2 country code.

    Example:
        location="Oxford Street"
        city="London"
        country_code="GB"

    Returns:
        Traffic data for the nearest available road segment.
    """

    api_key = os.getenv("TOMTOM_API_KEY")

    if not api_key:
        return "TomTom API key is missing."

    country_code = country_code.strip().upper()

    if len(country_code) != 2 or not country_code.isascii() or not country_code.isalpha():
        return "Please provide a valid two-letter country code."

    try:

        # Step 1: Search for the requested road

        query = f"{location}, {city}"
        encoded_location = quote(query, safe="")

        search_url = (
            f"https://api.tomtom.com/search/2/"
            f"search/{encoded_location}.json"
        )

        search_params = {
            "key": api_key,
            "limit": 5,
            "countrySet": country_code,
            "idxSet": "Str,Addr,Xstr"
        }

        search_response = requests.get(
            search_url,
            params=search_params,
            timeout=10
        )

        search_response.raise_for_status()

        results = search_response.json().get("results", [])

        if not results:
            return f"Could not find {query}."


        # Step 2: Validate the returned location

        matched_result = None

        for result in results:

            address = result.get("address", {})

            returned_country = address.get("countryCode", "")

            returned_address = address.get(
                "freeformAddress", ""
            )

            returned_street = address.get("streetName", "")

            if (
                returned_country.upper() == country_code
                and city.casefold() in returned_address.casefold()
                and location.casefold() in returned_street.casefold()
            ):
                matched_result = result
                break

        if matched_result is None:
            return (
                f"Could not verify the requested road: {query}. "
                "Please provide a more specific location."
            )

        position = matched_result["position"]

        latitude = position["lat"]
        longitude = position["lon"]

        resolved_location = matched_result["address"].get(
            "freeformAddress", query
        )


        # Step 3: Retrieve traffic flow data

        traffic_url = (
            "https://api.tomtom.com/traffic/services/4/"
            "flowSegmentData/absolute/10/json"
        )

        traffic_params = {
            "key": api_key,
            "point": f"{latitude},{longitude}",
            "unit": "KMPH"
        }

        traffic_response = requests.get(
            traffic_url,
            params=traffic_params,
            timeout=10
        )

        traffic_response.raise_for_status()

        traffic_data = traffic_response.json().get(
            "flowSegmentData"
        )

        if not traffic_data:
            return f"Traffic data is unavailable near {query}."


        # Step 4: Extract traffic information

        current_speed = traffic_data["currentSpeed"]
        free_flow_speed = traffic_data["freeFlowSpeed"]

        current_travel_time = traffic_data["currentTravelTime"]
        free_flow_travel_time = traffic_data["freeFlowTravelTime"]

        confidence = traffic_data.get("confidence")
        road_closure = traffic_data.get("roadClosure")


        # Step 5: Calculate congestion and delay

        congestion = None

        if free_flow_speed > 0:
            congestion = round(
                max(
                    0,
                    (1 - current_speed / free_flow_speed) * 100
                ),
                2
            )

        delay = max(
            0,
            current_travel_time - free_flow_travel_time
        )

        if road_closure is True:
            status = "Road Closed"

        elif congestion is None:
            status = "Unknown"

        elif congestion < 10:
            status = "Free Flow"

        elif congestion < 30:
            status = "Light Traffic"

        elif congestion < 60:
            status = "Moderate Traffic"

        else:
            status = "Heavy Traffic"

        congestion_text = (
            f"{congestion}%"
            if congestion is not None
            else "N/A"
        )

        closure_text = (
            "Yes" if road_closure is True
            else "No" if road_closure is False
            else "Unknown"
        )


        # Step 6: Return formatted response

        return (
            f"Requested location: {query}, {country_code}\n"
            f"Resolved location: {resolved_location}\n"
            f"- Scope: Nearest available road segment\n"
            f"- Latitude: {latitude}\n"
            f"- Longitude: {longitude}\n"
            f"- Traffic status: {status}\n"
            f"- Current speed: {current_speed} km/h\n"
            f"- Free flow speed: {free_flow_speed} km/h\n"
            f"- Estimated congestion: {congestion_text}\n"
            f"- Segment travel time: {current_travel_time} seconds\n"
            f"- Free flow travel time: {free_flow_travel_time} seconds\n"
            f"- Traffic delay: {delay} seconds\n"
            f"- Road closed: {closure_text}\n"
            f"- Data confidence: {confidence}"
        )

    except requests.Timeout:
        return "The traffic service request timed out."

    except requests.HTTPError as error:

        if error.response is None:
            return "Traffic API request failed."

        status_code = error.response.status_code

        if status_code == 400:

            if "point too far" in error.response.text.lower():
                return (
                    f"Traffic data is unavailable near "
                    f"{location}, {city}."
                )

            return "Invalid traffic API request."

        if status_code in (401, 403):
            return "Invalid API key or missing API permissions."

        if status_code == 429:
            return "TomTom API usage limit exceeded."

        return f"Traffic API returned HTTP error: {status_code}"

    except requests.RequestException:
        return "Could not connect to the traffic service."

    except (KeyError, TypeError, ValueError, IndexError):
        return "Unexpected traffic API response."


@tool
def get_football_info(
    action: Literal["live", "fixtures", "teams", "standings"],
    date: str = "",
    team_name: str = "",
    league_id: int = 0,
    season: int = 0
) -> str:
    """
    Get football information using API-Football.

    Args:
        action: Type of football information:
                live, fixtures, teams, or standings.
        date: Match date in YYYY-MM-DD format.
              Defaults to today in Amman for fixtures.
        team_name: Team name for team search.
        league_id: Official API-Football league ID.
                   Optional for fixtures and live matches,
                   required for standings.
        season: Season starting year, required for standings.
                Example: 2024 for the 2024/2025 season.

    Returns:
        A concise football information report.
    """

    api_key = os.getenv("API_SPORTS_KEY")

    if not api_key:
        return "API-SPORTS key is missing."

    base_url = "https://v3.football.api-sports.io"

    headers = {
        "x-apisports-key": api_key
    }

    try:

        # Step 1: Select the API endpoint

        if action == "live":

            endpoint = "fixtures"

            params = {
                "live": str(league_id) if league_id else "all",
                "timezone": "Asia/Amman"
            }

        elif action == "fixtures":

            if not date:
                date = datetime.now(
                    ZoneInfo("Asia/Amman")
                ).strftime("%Y-%m-%d")

            datetime.strptime(date, "%Y-%m-%d")

            endpoint = "fixtures"

            params = {
                "date": date,
                "timezone": "Asia/Amman"
            }

            if league_id:
                if not season:
                    return "Please provide the league season."

                params["league"] = league_id
                params["season"] = season

        elif action == "teams":

            if len(team_name.strip()) < 3:
                return "Please provide a valid team name."

            endpoint = "teams"

            params = {
                "search": team_name.strip()
            }

        elif action == "standings":

            if not league_id or not season:
                return (
                    "League ID and season are required "
                    "for standings."
                )

            endpoint = "standings"

            params = {
                "league": league_id,
                "season": season
            }

        else:
            return "Invalid football action."


        # Step 2: Send API request

        response = requests.get(
            f"{base_url}/{endpoint}",
            headers=headers,
            params=params,
            timeout=15
        )

        response.raise_for_status()

        data = response.json()


        # Step 3: Check API errors

        errors = data.get("errors")

        if errors:
            return f"Football API error: {errors}"

        results = data.get("response", [])

        if not results:
            return (
                "No football data found for this request."
            )


        # Step 4: Format live matches and fixtures

        output = []

        if action in ("live", "fixtures"):

            output.append(
                f"Available matches: {len(results)}"
            )

            for item in results[:10]:

                fixture = item["fixture"]
                teams = item["teams"]
                goals = item["goals"]
                league = item["league"]

                home = teams["home"]["name"]
                away = teams["away"]["name"]

                home_goals = goals.get("home")
                away_goals = goals.get("away")

                match_date = fixture["date"]
                status = fixture["status"]["long"]
                elapsed = fixture["status"].get("elapsed")

                score = (
                    f"{home_goals} - {away_goals}"
                    if home_goals is not None
                    and away_goals is not None
                    else "Not available"
                )

                output.append(
                    f"\nLeague: {league['name']}\n"
                    f"Match: {home} vs {away}\n"
                    f"Date: {match_date}\n"
                    f"Score: {score}\n"
                    f"Status: {status}\n"
                    f"Elapsed: {elapsed if elapsed is not None else 'N/A'}"
                )


        # Step 5: Format team information

        elif action == "teams":

            for item in results[:5]:

                team = item["team"]
                venue = item.get("venue") or {}

                output.append(
                    f"\nTeam: {team['name']}\n"
                    f"Team ID: {team['id']}\n"
                    f"Country: {team.get('country')}\n"
                    f"Founded: {team.get('founded')}\n"
                    f"Stadium: {venue.get('name')}\n"
                    f"Capacity: {venue.get('capacity')}"
                )


        # Step 6: Format league standings

        elif action == "standings":

            league = results[0]["league"]

            output.append(
                f"League: {league['name']}\n"
                f"Season: {league['season']}\n"
            )

            for group in league.get("standings", [])[:3]:

                if group:
                    output.append(
                        f"\nGroup: {group[0].get('group', 'Standings')}"
                    )

                for row in group[:10]:

                    output.append(
                        f"{row['rank']}. "
                        f"{row['team']['name']} | "
                        f"Points: {row['points']} | "
                        f"Played: {row['all']['played']} | "
                        f"Won: {row['all']['win']} | "
                        f"Draw: {row['all']['draw']} | "
                        f"Lost: {row['all']['lose']}"
                    )


        # Step 7: Return concise output

        return "\n".join(output)[:6000]


    except requests.Timeout:

        return "Football API request timed out."

    except requests.HTTPError as error:

        status_code = (
            error.response.status_code
            if error.response is not None
            else "unknown"
        )

        if status_code in (401, 403):
            return "Invalid API key or missing permissions."

        if status_code == 429:
            return "API-SPORTS request limit exceeded."

        return f"Football API returned HTTP error: {status_code}"

    except requests.RequestException:

        return "Could not connect to the football API."

    except ValueError:

        return "Invalid date or API response."

    except (KeyError, TypeError, IndexError):

        return "Unexpected football API response."


# Make tool list
tools = [
    search_tool,
    calculator,
    get_stock_price,
    get_current_weather,
    get_current_traffic,
    get_football_info,
    purchase_stock
]



