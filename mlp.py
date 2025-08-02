import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Salvar as configurações atuais
original_max_columns = pd.get_option('display.max_columns')

# Ajustar as configurações de exibição do pandas para mostrar todas as colunas
pd.set_option('display.max_columns', None)

# Carregar os dados
df = pd.read_excel("Churn_Modelling.xlsx", engine="openpyxl")

# Restaurar as configurações originais
pd.set_option('display.max_columns', original_max_columns)

# Separar entradas e saídas
X = df.iloc[:, [3, 6, 7, 8, 9, 10, 11, 12]].values
y = df.iloc[:, 13].values

# Codificação de rótulos
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

# Divisão em conjunto de treinamento e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Normalização/Tratamento dos dados
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Definir o modelo
mlp = MLPClassifier(hidden_layer_sizes=(6, 4), activation='relu', solver='adam', max_iter=1, alpha=0.0001, random_state=42, warm_start=True, verbose=True)

# Treinar o modelo e registrar a acurácia em cada época
num_epochs = 100
accuracy = []

for epoch in range(num_epochs):
    mlp.fit(X_train, y_train)
    y_pred = mlp.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    accuracy.append(acc)
    print(f"Época {epoch+1}/{num_epochs} - Acurácia: {acc:.4f}")

# Plotar o gráfico de evolução da função de custo (loss) por época
plt.figure(figsize=(12, 6))
plt.plot(mlp.loss_curve_, label='Loss', color='blue')
plt.title('Evolução da Função de Custo durante o Treinamento')
plt.xlabel('Épocas')
plt.ylabel('Função de Custo')
plt.legend()
plt.grid(True)
plt.show()

# Plotar o gráfico de evolução da acurácia por época
plt.figure(figsize=(12, 6))
plt.plot(accuracy, label='Acurácia', color='green')
plt.title('Evolução da Acurácia durante o Treinamento')
plt.xlabel('Épocas')
plt.ylabel('Acurácia')
plt.legend()
plt.grid(True)
plt.show()

# Avaliar o modelo
final_accuracy = mlp.score(X_test, y_test)
print("Acurácia final do modelo:", final_accuracy)
print("Número de épocas:", mlp.n_iter_)

# Realizar previsões no conjunto de teste
previsoes = mlp.predict(X_test)

# Relatório de classificação
print("Classes presentes nos dados de teste:", np.unique(y_test))
relatorio_classificacao = classification_report(y_test, previsoes, zero_division=1)
print("Relatório de Classificação:\n", relatorio_classificacao)

# Matriz de Confusão
matriz_confusao = confusion_matrix(y_test, previsoes)

# Plotando a matriz de confusão com tons de verde mais distintos
plt.figure(figsize=(10, 8))
sns.heatmap(matriz_confusao, annot=True, fmt="d", cmap="Greens", vmin=0, vmax=matriz_confusao.max())
plt.title("Matriz de Confusão")
plt.xlabel("Classe Prevista")
plt.ylabel("Classe Real")
plt.show()

# Criar gráfico comparando as previsões com as saídas reais
plt.figure(figsize=(14, 7))
indices = np.arange(len(y_test))

plt.plot(indices, y_test, label='Real', color='blue', linestyle='-', marker='o')
plt.plot(indices, previsoes, label='Previsões', color='red', linestyle='-', marker='x')

# Adicionar marcadores para os pontos onde as previsões diferem das saídas reais
for i in range(len(y_test)):
    if y_test[i] != previsoes[i]:
        plt.plot(i, y_test[i], 'go')  # Marcador verde para discrepância na saída real
        plt.plot(i, previsoes[i], 'go')  # Marcador amarelo para discrepância na previsão

plt.legend(loc='upper right')
plt.xlabel('Amostras')
plt.ylabel('Status do Cliente')
plt.title('Comparação entre Clientes que Deixaram e Permaneceram no Banco')
plt.ylim(-1, 2)  # Ajustar limites do eixo y para -1 a 2
plt.show()

# Função para prever e comparar se um cliente específico deixará o banco
def prever_cliente(linha):
    cliente = X[linha].reshape(1, -1)
    cliente_normalizado = scaler.transform(cliente)
    previsao_cliente = mlp.predict(cliente_normalizado)
    status_real = y[linha]

    if previsao_cliente == 1:
        print(f"O cliente da linha {linha+1} deixará o banco (Previsão).")
    else:
        print(f"O cliente da linha {linha+1} permanecerá no banco (Previsão).")

    if status_real == 1:
        print(f"O cliente da linha {linha+1} deixou o banco (Real).")
    else:
        print(f"O cliente da linha {linha+1} permaneceu no banco (Real).")

# Prever e comparar para uma linha específica
cliente = df.iloc[0]
print(cliente)
prever_cliente(0)
