import psycopg2

def connect_to_db():
    try:
        # Conexión a la base de datos
        connection = psycopg2.connect(
            user="postgres",
            password="password",
            host="localhost",
            port="5432",
            database="biomedic"
        )
        
        cursor = connection.cursor()
        
        # Acceder al esquema umls y a la tabla mrdef
        cursor.execute("SET search_path TO umls;")
        cursor.execute("SELECT * FROM mrdef;")
        
        # Obtener los resultados
        records = cursor.fetchall()
        
        for record in records:
            print(record)
        
    except (Exception, psycopg2.Error) as error:
        print("Error al conectar a PostgreSQL", error)
    finally:
        if connection:
            cursor.close()
            connection.close()
            print("Conexión a PostgreSQL cerrada")

if __name__ == "__main__":
    connect_to_db()