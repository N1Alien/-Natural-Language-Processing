# SPAM CLASSIFICATION - MAX PERFORMANCE VERSION
# Random Forest Pipeline + Quantum VQC Comparison

import numpy as np
import pandas as pd
import string
import nltk
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import chi2, SelectFromModel
from sklearn.utils.class_weight import compute_class_weight
from sklearn.pipeline import Pipeline
import torch
import torch.nn as nn
import warnings
warnings.filterwarnings('ignore')

# 1. USTAWIENIA MAX
print("=== MAX PERFORMANCE MODE ===")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # GPU jesli jest
print(f"Using device: {device}")
sns.set_style("whitegrid")
n_jobs = -1 # UZYJ WSZYSTKICH RDZENI CPU

# 2. POBRANIE DANYCH NLTK
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
lemmatizer = nltk.WordNetLemmatizer()
stopwords = set(nltk.corpus.stopwords.words("english"))

# 3. FUNKCJA CZYSZCZENIA
def clean_text(text):
    text = text.lower()
    text = ''.join([c for c in text if c not in string.punctuation])
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stopwords and len(w) > 2]
    return ' '.join(tokens)

# 4. WCZYTANIE DANYCH
print("Loading data...")
spam_dataset = pd.read_csv('spam.csv', encoding="ISO-8859-1", usecols=[0, 1], names=['Spam', 'Text'], skiprows=1)
spam_dataset['Spam'] = spam_dataset['Spam'].replace(['ham', 'spam'], [0, 1]).astype(int)
spam_dataset['Cleaned_Text'] = spam_dataset['Text'].apply(clean_text)

# 5. PODZIAL DANYCH
X = spam_dataset['Cleaned_Text']
y = spam_dataset['Spam'].values.astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Train: {len(X_train)}, Test: {len(X_test)}")

# === PART 1: RANDOM FOREST PIPELINE NA MAXA ===
print("\n=== PART 1: RANDOM FOREST PIPELINE MAX GRIDSEARCH ===")

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('selector', SelectFromModel(RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=n_jobs), threshold=0.0005)), # nizszy prog = wiecej cech
    ('rf', RandomForestClassifier(random_state=42, n_jobs=n_jobs))
])

# MAX SIATKA: 3*3*3*3*4*3 = 972 kombinacje
param_grid = {
    'tfidf__ngram_range': [(1,1), (1,2), (1,3)], # dodane trigramy
    'tfidf__max_df': [0.8, 0.9, 1.0],
    'tfidf__min_df': [1, 2, 3],
    'rf__n_estimators': [200, 300, 500], # wiecej drzew
    'rf__max_depth': [10, 20, 30, None], # glebsze drzewa
    'rf__min_samples_split': [2, 5, 10]
}

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=5, # 5-fold zamiast 3-fold = dokladniej
    scoring='f1',
    n_jobs=n_jobs,
    verbose=2,
    refit=True # przetrenuj najlepszy model na wszystkich danych
)

start = time.time()
grid.fit(X_train, y_train) # TO POTRWA 20-40 MIN NA CPU
train_time = time.time() - start

best_pipeline = grid.best_estimator_
print(f"\nBest params: {grid.best_params_}")

# PREDYKCJE I METRYKI
preds = best_pipeline.predict(X_test)
acc = accuracy_score(y_test, preds)
f1 = f1_score(y_test, preds)
n_features = best_pipeline.named_steps['selector'].get_support().sum()

print(f"\nRandom Forest MAX Results:")
print(f" Accuracy: {acc*100:.3f}%")
print(f" F1 Score: {f1:.5f}")
print(f" Features selected: {n_features}")
print(f" Training Time: {train_time/60:.2f} min")
print("\nClassification Report:")
print(classification_report(y_test, preds))

# === PART 2: EXTRA - QUANTUM VQC NA MAXA ===
print("\n=== EXTRA SECTION: QUANTUM VQC MAX ===")

# 40 -> 80 CECH DLA VQC ZEBY BYLO LEPIEJ
tfidf_temp = TfidfVectorizer(max_df=0.9, min_df=2, ngram_range=(1,2))
X_full = tfidf_temp.fit_transform(spam_dataset['Cleaned_Text'])
chi_scores, _ = chi2(X_full, y)
top80_idx = np.argsort(chi_scores)[-80:] # 80 zamiast 40
X_80 = X_full[:, top80_idx].toarray()

scaler = MinMaxScaler(feature_range=(0, np.pi))
X_scaled = scaler.fit_transform(X_80)
Xq_train, Xq_test, yq_train, yq_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
Xq_train_t = torch.tensor(Xq_train, dtype=torch.float32).to(device)
Xq_test_t = torch.tensor(Xq_test, dtype=torch.float32).to(device)
yq_train_t = torch.tensor(yq_train.astype(np.float32), dtype=torch.float32).to(device)

# VQC 16 KUBITOW ZAMIAST 8
class VQC16(nn.Module):
    def __init__(self, n_qubits=16, n_layers=4, features=80): # 4 warstwy, 16 kubitow
        super().__init__()
        self.n_qubits = n_qubits
        self.features_per_qubit = features // n_qubits
        self.weights = nn.Parameter(torch.randn(n_layers, n_qubits) * 0.1)

    def forward(self, x):
        x = x.view(-1, self.n_qubits, self.features_per_qubit)
        angles = torch.sum(x, dim=2)
        expectation = torch.zeros(x.shape[0]).to(device)
        for l in range(self.weights.shape[0]):
            angles = angles + self.weights[l].unsqueeze(0)
            entangled = angles * torch.roll(angles, 1, dims=1)
            expectation = expectation + torch.sum(torch.cos(entangled), dim=1)
        return torch.sigmoid(expectation * 0.05)

model = VQC16().to(device)
class_weights = compute_class_weight('balanced', classes=np.array([0,1]), y=yq_train)
sample_weights = torch.tensor([class_weights[int(i)] for i in yq_train], dtype=torch.float32).to(device)
loss_fn = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.02) # mniejszy lr dla stabilnosci

print("Training VQC MAX for 200 epochs...")
start_vqc = time.time()
for epoch in range(200): # 200 EPOCH ZAMIAST 35
    model.train()
    epoch_loss = 0
    for i in range(0, len(Xq_train_t), 1024): # wiekszy batch
        xb = Xq_train_t[i:i+1024]
        yb = yq_train_t[i:i+1024]
        wb = sample_weights[i:i+1024]
        optimizer.zero_grad()
        out = model(xb).squeeze()
        loss = (loss_fn(out, yb) * wb).mean()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    if (epoch+1) % 20 == 0:
        print(f"Epoch {epoch+1}/200, Loss: {epoch_loss:.4f}")
train_time_vqc = time.time() - start_vqc

model.eval()
with torch.no_grad():
    preds_vqc = (model(Xq_test_t).squeeze() > 0.3).int() # prog 0.3
    acc_vqc = accuracy_score(yq_test, preds_vqc.cpu())
    f1_vqc = f1_score(yq_test, preds_vqc.cpu())

print(f"\nQuantum VQC MAX Results:")
print(f" Accuracy: {acc_vqc*100:.3f}%")
print(f" F1 Score: {f1_vqc:.5f}")
print(f" Training Time: {train_time_vqc:.2f}s")

# === WYKRESY ===
models = ['RF MAX', 'Quantum VQC 16q']
accuracy = [acc*100, acc_vqc*100]
f1_scores = [f1, f1_vqc]
features = [n_features, 80]
times = [train_time, train_time_vqc]

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.bar(models, accuracy, color=['#4C72B0', '#55A868'])
plt.ylabel('Accuracy (%)')
plt.title('MAX Accuracy Comparison')
plt.ylim(90, 99)
plt.subplot(1, 2, 2)
plt.bar(models, f1_scores, color=['#4C72B0', '#55A868'])
plt.ylabel('F1 Score')
plt.title('MAX F1 Score Comparison')
plt.ylim(0.7, 1.0)
plt.tight_layout()
plt.savefig('results_max.png') # zapisz wykres
plt.show()

print("\n=== FINAL MAX COMPARISON ===")
print(f"RF: {acc*100:.3f}% acc, {f1:.5f} F1, {n_features} features, {train_time/60:.2f} min")
print(f"VQC: {acc_vqc*100:.3f}% acc, {f1_vqc:.5f} F1, 80 features, {train_time_vqc:.2f} s")