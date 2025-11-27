import random
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import osmnx as ox
from deap import base, creator, tools, algorithms
import gerador_dados 

#Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
#.\venv\Scripts\activate
#python otimizacao_cvrp.py


# --- 1. CONFIGURAÇÕES ---
CAPACIDADE_VEICULO = 15
N_CLIENTES = 15
N_POPULACAO = 400
N_GERACOES = 150   
PROB_CX = 0.8        
PROB_MUT = 0.2       

# --- 2. PREPARAÇÃO ---
print("--- Carregando Dados ---")
cenario = gerador_dados.gerar_cenario_bh(n_clientes=N_CLIENTES)
matriz_distancias = gerador_dados.calcular_matriz_distancias_reais(cenario)

demandas = cenario['demandas']
ids_reais = [cenario['deposito']] + cenario['clientes']
demandas_vetor = np.array([demandas[id] for id in ids_reais])

# --- 3. DEAP SETUP ---
if "FitnessMin" not in creator.__dict__:
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
if "Individual" not in creator.__dict__:
    creator.create("Individual", list, fitness=creator.FitnessMin)

toolbox = base.Toolbox()
toolbox.register("indices", random.sample, range(N_CLIENTES), N_CLIENTES)
toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.indices)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

def evalCVRP(individual):
    distancia = 0.0
    carga = 0.0
    local_atual = 0 
    for gene in individual:
        idx = gene + 1
        demanda = demandas_vetor[idx]
        if carga + demanda <= CAPACIDADE_VEICULO:
            distancia += matriz_distancias[local_atual][idx]
            carga += demanda
            local_atual = idx
        else:
            distancia += matriz_distancias[local_atual][0]
            distancia += matriz_distancias[0][idx]
            carga = demanda
            local_atual = idx
    distancia += matriz_distancias[local_atual][0]
    return (distancia),

toolbox.register("evaluate", evalCVRP)
toolbox.register("mate", tools.cxOrdered)
toolbox.register("mutate", tools.mutShuffleIndexes, indpb=0.05)
toolbox.register("select", tools.selTournament, tournsize=3)

# --- 4. FUNÇÃO DE VISUALIZAÇÃO DUPLA (COM E SEM SETAS) ---
def plotar_resultado_no_mapa(melhor_ind):
    print("\nGerando mapas das rotas...")
    G = cenario['grafo']
    
    # Cores para cada caminhão
    cores = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'cyan', 'magenta']
    
    # Função interna que desenha o mapa baseada na configuração 'com_setas'
    def gerar_grafico(com_setas):
        titulo_tipo = "Com Sentido das Vias" if com_setas else "Visualização Limpa"
        print(f"   -> Gerando gráfico: {titulo_tipo}...")
        
        # 1. Configura o Plot base
        fig, ax = ox.plot_graph(G, node_size=0, edge_color='#eeeeee', 
                                bgcolor='white', show=False, close=False, figsize=(14, 14))
        
        #Desenha as setas de trânsito (mão das ruas)
        if com_setas:
            for u, v in G.edges():
                try:
                    x1, y1 = G.nodes[u]['x'], G.nodes[u]['y']
                    x2, y2 = G.nodes[v]['x'], G.nodes[v]['y']
                    ax.annotate("",
                                xy=(x2, y2), xycoords='data',
                                xytext=(x1, y1), textcoords='data',
                                arrowprops=dict(arrowstyle="->", color="#999999", 
                                                lw=0.5, shrinkA=5, shrinkB=5, alpha=0.7))
                except: pass

        carga = 0
        rota_atual_ids = [ids_reais[0]] 
        caminhao_idx = 0
        
        # Função auxiliar para desenhar trecho
        def desenhar_trecho(u, v, cor):
            try:
                caminho = nx.shortest_path(G, u, v, weight='length')
                xs = [G.nodes[node]['x'] for node in caminho]
                ys = [G.nodes[node]['y'] for node in caminho]
                ax.plot(xs, ys, color=cor, linewidth=2.5, alpha=0.9, zorder=3)
                
                # Se o mapa for com setas, desenha setas TAMBÉM na rota do caminhão
                if com_setas:
                    mid_idx = len(xs) // 2
                    if mid_idx < len(xs) - 1:
                         ax.annotate("", xy=(xs[mid_idx+1], ys[mid_idx+1]), xytext=(xs[mid_idx], ys[mid_idx]),
                                    arrowprops=dict(arrowstyle="->", color=cor, lw=2, mutation_scale=15))
            except: pass

        # Lógica de desenho das rotas
        for gene in melhor_ind:
            cliente_idx = gene + 1
            demanda = demandas_vetor[cliente_idx]
            cliente_osm_id = ids_reais[cliente_idx]
            
            if carga + demanda <= CAPACIDADE_VEICULO:
                desenhar_trecho(rota_atual_ids[-1], cliente_osm_id, cores[caminhao_idx % len(cores)])
                rota_atual_ids.append(cliente_osm_id)
                carga += demanda
            else:
                desenhar_trecho(rota_atual_ids[-1], ids_reais[0], cores[caminhao_idx % len(cores)])
                caminhao_idx += 1
                rota_atual_ids = [ids_reais[0]]
                desenhar_trecho(ids_reais[0], cliente_osm_id, cores[caminhao_idx % len(cores)])
                rota_atual_ids.append(cliente_osm_id)
                carga = demanda
                
        desenhar_trecho(rota_atual_ids[-1], ids_reais[0], cores[caminhao_idx % len(cores)])

        # 2. Plotar os Pontos
        x_dep, y_dep = G.nodes[ids_reais[0]]['x'], G.nodes[ids_reais[0]]['y']
        ax.scatter(x_dep, y_dep, c='black', s=200, marker='*', label='Depósito', zorder=10)
        
        for idx in range(1, len(ids_reais)):
            nid = ids_reais[idx]
            ax.scatter(G.nodes[nid]['x'], G.nodes[nid]['y'], c='blue', s=50, zorder=5, edgecolors='white')

        plt.title(f"Rotas Otimizadas - Distância: {evalCVRP(melhor_ind)[0]:.0f}m", fontsize=12)
        plt.legend(loc='upper right')
        plt.show()

    # --- GERA OS DOIS GRÁFICOS ---
    gerar_grafico(com_setas=False) # 1. Mapa Limpo
    gerar_grafico(com_setas=True)  # 2. Mapa Técnico
    
# --- 5. EXECUÇÃO ---
def main():
    print("\n--- Otimização Evolutiva ---")
    pop = toolbox.population(n=N_POPULACAO)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("min", np.min)
    
    pop, log = algorithms.eaSimple(pop, toolbox, cxpb=PROB_CX, mutpb=PROB_MUT, 
                                   ngen=N_GERACOES, stats=stats, verbose=True)
    
    melhor_ind = tools.selBest(pop, 1)[0]
    
    # Decodifica texto
    print("\n--- DETALHAMENTO DA FROTA ---")
    carga = 0
    caminhao_id = 1
    rota_txt = []
    for gene in melhor_ind:
        idx = gene + 1
        demanda = demandas_vetor[idx]
        if carga + demanda <= CAPACIDADE_VEICULO:
            rota_txt.append(f"Cli{gene}({demanda})")
            carga += demanda
        else:
            print(f"Caminhão {caminhao_id} (Cor {caminhao_id}): Depósito -> {rota_txt} -> Depósito (Carga: {carga})")
            caminhao_id += 1
            rota_txt = [f"Cli{gene}({demanda})"]
            carga = demanda
    print(f"Caminhão {caminhao_id} (Cor {caminhao_id}): Depósito -> {rota_txt} -> Depósito (Carga: {carga})")
    
    # Plota
    plotar_resultado_no_mapa(melhor_ind)

if __name__ == "__main__":
    main()