# chargement des données
import  pandas as pd
namefile= 'Fromages calories sodium calcium li.txt'
data= pd.read_csv(namefile,sep=r'\s+')
pd.set_option('display.max_columns', None)
pd.set_option('display.expand_frame_repr', False)
print(data.head(29))


# Description des données
print("\nType de données :")
import pandas as pd
namefile= 'Fromages calories sodium calcium li.txt'
names = ['calories',  'sodium', 'calcium', 'lipides', 'retinol',  'folates',  'proteines', 'cholesterol',  'magnesium']
data= pd.read_csv(namefile,sep=r'\s+')
typed = data.dtypes
print(typed)


# Vérifier les valeurs nulles pour chaque catégorie
print("\nVérifier les valeurs nulles:")
namefile= 'Fromages calories sodium calcium li.txt'
names = ['calories', 'sodium', 'calcium', 'lipides', 'retinol', 'folates', 'proteines', 'cholesterol', 'magnesium']
data = pd.read_csv(namefile, sep=r'\s+')
for column in data.columns:
    null_values = data[column].isnull().sum()
    if null_values == 0:
        print(f"{column}: non null")
    else:
        print(f"{column}: {null_values} valeurs nulles")


#histogramme
import matplotlib.pyplot as plt
import pandas as pd
namefile = 'Fromages calories sodium calcium li.txt'
names = ['calories', 'sodium', 'calcium', 'lipides', 'retinol', 'folates', 'proteines', 'cholesterol','magnesium']
data = pd.read_csv(namefile, sep=r'\s+')
data.hist(figsize=(10, 8))
plt.show()


#plots
import matplotlib.pyplot as plt
import pandas as pd
namefile = 'Fromages calories sodium calcium li.txt'
names = ['calories',  'sodium', 'calcium', 'lipides', 'retinol',  'folates',  'proteines', 'cholesterol',  'magnesium']
data= pd.read_csv(namefile,sep=r'\s+')
data.plot(kind='density', subplots=True, layout=(3,3), sharex=False, figsize=(8,6))
plt.show()


# Description statistique des données numériques
#print("\nDescription statistique des données numériques :")
#print(data.describe())

#stat descriptive
print("\nstat descriptive des données  :")
namefile = 'Fromages calories sodium calcium li.txt'
names = ['calories', 'sodium', 'calcium', 'lipides', 'folates', 'proteines', 'cholesterol', 'magnesium']
data= pd.read_csv(namefile, sep=r'\s+')
description = data.describe()
print(description)


import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Sélection des caractéristiques numériques
features = ['calories', 'sodium', 'calcium', 'lipides', 'folates', 'proteines', 'cholesterol', 'magnesium']
X = data[features]
# Normalisation des données
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
import matplotlib.pyplot as plt
import pandas as pd
namefile = 'Fromages calories sodium calcium li.txt'
names = ['calories',  'sodium', 'calcium', 'lipides', 'retinol',  'folates',  'proteines', 'cholesterol',  'magnesium']
data= pd.read_csv(namefile,sep=r'\s+')
data.hist(figsize=(10, 8))
plt.show()


# Classification ascendante hiérarchique (CAH)
Z = linkage(X_scaled, method='ward')
plt.figure(figsize=(10, 5))
plt.title("Dendrogramme CAH")
dendrogram(Z)
plt.show()

# K-means
k = 3  # Nombre de clusters
kmeans = KMeans(n_clusters=k, random_state=42)
kmeans.fit(X_scaled)

# Obtention des étiquettes des clusters
labels_kmeans = kmeans.labels_

# Ajout des labels dans les données
data['Cluster_kmeans'] = labels_kmeans

# Affichage des données avec les clusters attribués
print(data.head(29))


import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Liste des nombres de clusters à tester
k_values = range(2, 10)

# Initialisation d'une liste pour stocker les valeurs de l'inertie intra-cluster
inertia_values = []

# Initialisation d'une liste pour stocker les valeurs de silhouette moyenne
silhouette_scores = []

# Calcul de l'inertie intra-cluster et du score de silhouette pour chaque nombre de clusters
for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia_values.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))


# Affichage du graphique de la méthode du coude
plt.figure(figsize=(10, 5))
plt.plot(k_values, inertia_values, marker='o')
plt.title("Méthode du coude")
plt.xlabel("Nombre de clusters")
plt.ylabel("Inertie intra-cluster")
plt.show()


# Affichage du graphique de la silhouette moyenne
plt.figure(figsize=(10, 5))
plt.plot(k_values, silhouette_scores, marker='o')
plt.title("Silhouette moyenne")
plt.xlabel("Nombre de clusters")
plt.ylabel("Score de silhouette")
plt.show()


import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
# Charger les données depuis le fichier fromage.txt
namefile = 'Fromages calories sodium calcium li.txt'
data = pd.read_csv(namefile, sep=r'\s+', index_col=0)
# Prétraitement des données (par exemple, standardisation)
Fromages_cr = (data - data.mean()) / data.std()
# Initialiser et entraîner le modèle K-Means
kmeans = KMeans(n_clusters=3)
kmeans.fit(Fromages_cr)
# Réduire la dimensionnalité avec l'ACP
acp = PCA(n_components=2).fit_transform(Fromages_cr)
# Visualisation des clusters avec des couleurs différentes
for couleur, k in zip(['red', 'blue', 'green', 'purple'], range(3)):
    plt.scatter(acp[kmeans.labels_ == k, 0], acp[kmeans.labels_ == k, 1], c=couleur)
plt.title('Clusters de Fromages (K-Means)')
plt.xlabel('Composante principale 1')
plt.ylabel('Composante principale 2')
plt.show()


















