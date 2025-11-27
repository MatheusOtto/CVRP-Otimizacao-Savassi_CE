import osmnx as ox
import networkx as nx
import random
import matplotlib.pyplot as plt
import numpy as np

def gerar_cenario_bh(bairro="Savassi, Belo Horizonte, Brazil", n_clientes=15, semente=41):
    print(f" Baixando mapa de: {bairro}...")
    
    G = ox.graph_from_place(bairro, network_type='drive')
    
    # -------------------------------------------------

    largest_cc = max(nx.strongly_connected_components(G), key=len)
    G = G.subgraph(largest_cc).copy()
    # -------------------------------------------------

    G_proj = ox.project_graph(G)
    
    random.seed(semente)
    todos_nos = list(G_proj.nodes)
    
    # Garante nós suficientes
    if len(todos_nos) < n_clientes + 1:
        raise ValueError(f"O mapa é muito pequeno! Só tem {len(todos_nos)} nós.")

    deposito_id = todos_nos[0]
    clientes_ids = random.sample(todos_nos[1:], n_clientes)
    
    demandas = {id: random.randint(1, 5) for id in clientes_ids}
    demandas[deposito_id] = 0
    
    print(" Mapa processado e validado!")
    
    return {
        'grafo': G_proj,
        'deposito': deposito_id,
        'clientes': clientes_ids,
        'demandas': demandas
    }

def calcular_matriz_distancias_reais(dados):
    G = dados['grafo']
    todos_pontos = [dados['deposito']] + dados['clientes']
    n = len(todos_pontos)
    
    print(" Calculando matriz de distâncias reais...")
    matriz_dist = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            if i != j:
                try:
                    dist = nx.shortest_path_length(G, todos_pontos[i], todos_pontos[j], weight='length')
                    matriz_dist[i][j] = dist
                except nx.NetworkXNoPath:
                    matriz_dist[i][j] = 999999 # Penalidade
    
    return matriz_dist

def plotar_mapa_real(dados):
    G = dados['grafo']
    nc = ['red' if node == dados['deposito'] else 'blue' if node in dados['clientes'] else 'white' for node in G.nodes]
    ns = [100 if node == dados['deposito'] else 50 if node in dados['clientes'] else 0 for node in G.nodes]
    ox.plot_graph(G, node_color=nc, node_size=ns, node_zorder=2, bgcolor='white', edge_color='#999999')