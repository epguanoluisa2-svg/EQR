import psycopg2
import spacy
import networkx as nx
from concurrent.futures import ThreadPoolExecutor

# Conectar a la base de datos PostgreSQL
def connect_db():
    conn = psycopg2.connect(
        user="postgres",
        password="password",
        host="localhost",
        port="5432",
        database="corpus"
    )
    return conn

# Extraer datos de la base de datos
def fetch_data(conn):
    with conn.cursor() as cursor:
        cursor.execute("SELECT * FROM public.medmentions")
        rows = cursor.fetchall()
    print(f"Fetched {len(rows)} rows from the database.")
    return rows

# Construir el grafo de desambiguación
def build_graph(data):
    G = nx.Graph()
    for row in data:
        pmid, start, end, mention, semantic_type_id, entity_id = row
        G.add_node(mention, semantic_type_id=semantic_type_id, entity_id=entity_id)
    print(f"Graph built with {len(G.nodes)} nodes.")
    return G

# Procesar la frase de entrada
def process_input(text):
    nlp = spacy.load("en_core_web_sm")
    doc = nlp(text)
    terms = [ent.text for ent in doc.ents]
    print(f"Extracted terms from input text: {terms}")
    return terms

# Generar subgrafo basado en términos extraídos
def generate_subgraph(terms, graph):
    subgraph = graph.subgraph(terms)
    print(f"Subgraph generated with {len(subgraph.nodes)} nodes.")
    return subgraph

# Desambiguar términos
def disambiguate_terms(terms, graph):
    results = []
    for term in terms:
        if term in graph:
            node_data = graph.nodes[term]
            results.append(f"Término: {term} | CUI: {node_data['entity_id']} | Tipo: {node_data['semantic_type_id']}")
    print(f"Disambiguated terms: {results}")
    return results

# Main function
def main():
    conn = connect_db()
    data = fetch_data(conn)
    
    # Crear el nodo general con concurrencia
    with ThreadPoolExecutor() as executor:
        future = executor.submit(build_graph, data)
        graph = future.result()
    
    text = "The patient suffered a cerebral infarction after surgery."
    terms = process_input(text)
    
    # Generar subgrafo basado en la frase ingresada
    subgraph = generate_subgraph(terms, graph)
    
    results = disambiguate_terms(terms, subgraph)
    for result in results:
        print(result)

if __name__ == "__main__":
    main()