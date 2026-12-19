from backend.memory import conn, get_all_threads


with conn.cursor() as cursor:

    cursor.execute("SELECT version();")

    result = cursor.fetchone()

    print("PostgreSQL connection successful!")
    print(result["version"])


print("\nAvailable Threads:")

print(get_all_threads())