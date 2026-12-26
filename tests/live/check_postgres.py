from backend.memory import conn, get_all_threads

from tests.live._safety import require_test_database

require_test_database()

with conn.cursor() as cursor:

    cursor.execute("SELECT version();")

    result = cursor.fetchone()

    print("PostgreSQL connection successful!")
    print(result["version"])


print("\nAvailable Threads:")

print(get_all_threads())