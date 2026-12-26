import os


def require_test_database():

    expected_config = {
        "POSTGRES_HOST": "127.0.0.1",
        "POSTGRES_PORT": "55432",
        "POSTGRES_DB": "agentic_chatbot_test",
        "POSTGRES_USER": "test_user"
    }

    for key, expected_value in expected_config.items():

        if os.getenv(key) != expected_value:

            raise RuntimeError(
                "Live database checks require "
                "the isolated PostgreSQL test database."
            )