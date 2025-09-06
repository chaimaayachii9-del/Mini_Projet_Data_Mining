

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
