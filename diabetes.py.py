#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ========================================
# 1. IMPORT LIBRARY
# ========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, roc_auc_score
from sklearn.tree import plot_tree
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set style untuk visualisasi
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)

# In[2]:


# ========================================
# 2. LOAD DATASET
# ========================================
print("="*60)
print("LOADING DATASET")
print("="*60)

# Load dataset diabetes
df = pd.read_csv('diabetes.csv')

print("\n--- 5 Baris Pertama Data ---")
print(df.head())

print("\n--- Informasi Dataset ---")
print(df.info())

print("\n--- Statistik Deskriptif ---")
print(df.describe())

print("\n--- Distribusi Kelas Target ---")
print(df['Outcome'].value_counts())
print("\nPersentase:")
print(df['Outcome'].value_counts(normalize=True) * 100)


# In[3]:


# ========================================
# 3. EKSPLORASI DATA (EDA)
# ========================================
print("\n" + "="*60)
print("EKSPLORASI DATA")
print("="*60)

# Visualisasi distribusi target
plt.figure(figsize=(8, 5))
sns.countplot(x='Outcome', data=df, palette='viridis')
plt.title('Distribusi Kelas Diabetes', fontsize=14, fontweight='bold')
plt.xlabel('Outcome (0=Tidak Diabetes, 1=Diabetes)', fontsize=12)
plt.ylabel('Jumlah Pasien', fontsize=12)
plt.xticks([0, 1], ['Tidak Diabetes', 'Diabetes'])
for i, count in enumerate(df['Outcome'].value_counts().sort_index()):
    plt.text(i, count + 5, str(count), ha='center', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.show()

# Visualisasi distribusi fitur
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
axes = axes.ravel()

for i, col in enumerate(df.columns[:-1]):
    axes[i].hist(df[col], bins=30, color='steelblue', edgecolor='black', alpha=0.7)
    axes[i].set_title(f'Distribusi {col}', fontsize=11, fontweight='bold')
    axes[i].set_xlabel(col)
    axes[i].set_ylabel('Frekuensi')
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Korelasi antar fitur
plt.figure(figsize=(10, 8))
correlation = df.corr()
sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', 
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title('Heatmap Korelasi Antar Fitur', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# Boxplot untuk melihat hubungan fitur dengan target
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.ravel()

for i, col in enumerate(df.columns[:-1]):
    sns.boxplot(x='Outcome', y=col, data=df, palette='Set2', ax=axes[i])
    axes[i].set_title(f'{col} vs Diabetes', fontsize=11, fontweight='bold')
    axes[i].set_xlabel('Outcome')

plt.tight_layout()
plt.show()


# In[4]:


# ========================================
# 4. PRA-PEMROSESAN DATA
# ========================================
print("\n" + "="*60)
print("PRA-PEMROSESAN DATA")
print("="*60)

# Cek nilai yang hilang
print("\n--- Cek Missing Values ---")
print(df.isnull().sum())

# Cek nilai 0 yang tidak wajar (untuk beberapa kolom)
print("\n--- Cek Nilai 0 pada Kolom Tertentu ---")
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in zero_cols:
    zero_count = (df[col] == 0).sum()
    print(f"{col}: {zero_count} nilai 0 ({zero_count/len(df)*100:.2f}%)")

# Replace nilai 0 dengan NaN untuk kolom yang tidak logis bernilai 0
df_clean = df.copy()
for col in zero_cols:
    df_clean[col] = df_clean[col].replace(0, np.nan)

# Imputasi missing values dengan median
print("\n--- Imputasi Missing Values dengan Median ---")
for col in zero_cols:
    median_val = df_clean[col].median()
    df_clean[col].fillna(median_val, inplace=True)
    print(f"{col}: diisi dengan median = {median_val:.2f}")

# Verifikasi tidak ada missing values
print("\n--- Verifikasi Setelah Imputasi ---")
print(df_clean.isnull().sum())

print("\n--- Data Bersih Siap Digunakan ---")
print(df_clean.head())


# In[5]:


# ========================================
# 5. PERSIAPAN DATA UNTUK MODEL
# ========================================
print("\n" + "="*60)
print("PERSIAPAN DATA UNTUK MODEL")
print("="*60)

# Pisahkan fitur (X) dan target (y)
X = df_clean.drop('Outcome', axis=1)
y = df_clean['Outcome']

print(f"\nJumlah fitur: {X.shape[1]}")
print(f"Jumlah sampel: {X.shape[0]}")
print(f"\nNama fitur: {list(X.columns)}")

# Split data menjadi training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"\nData Training: {X_train.shape[0]} sampel")
print(f"Data Testing: {X_test.shape[0]} sampel")
print(f"\nDistribusi kelas di data training:")
print(y_train.value_counts())
print(f"\nDistribusi kelas di data testing:")
print(y_test.value_counts())


# In[6]:


# ========================================
# 6. MODEL A - DECISION TREE TANPA BATASAN (POTENSI OVERFIT)
# ========================================
print("\n" + "="*60)
print("MODEL A: DECISION TREE TANPA BATASAN")
print("="*60)

# Latih model tanpa batasan
model_A = DecisionTreeClassifier(random_state=42)
model_A.fit(X_train, y_train)

# Prediksi
y_train_pred_A = model_A.predict(X_train)
y_test_pred_A = model_A.predict(X_test)

# Evaluasi
print("\n--- EVALUASI MODEL A ---")
print("\n>>> Performa pada Data TRAINING <<<")
print(classification_report(y_train, y_train_pred_A))
train_acc_A = (y_train == y_train_pred_A).sum() / len(y_train)
print(f"Akurasi Training: {train_acc_A:.4f}")

print("\n>>> Performa pada Data TESTING <<<")
print(classification_report(y_test, y_test_pred_A))
test_acc_A = (y_test == y_test_pred_A).sum() / len(y_test)
print(f"Akurasi Testing: {test_acc_A:.4f}")

print(f"\n>>> Indikasi Overfitting <<<")
print(f"Perbedaan Akurasi (Train - Test): {train_acc_A - test_acc_A:.4f}")
print(f"Kedalaman Pohon: {model_A.get_depth()}")
print(f"Jumlah Daun: {model_A.get_n_leaves()}")

# Confusion Matrix Model A
cm_A = confusion_matrix(y_test, y_test_pred_A)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_A, annot=True, fmt='d', cmap='Reds',
            xticklabels=['Tidak Diabetes', 'Diabetes'],
            yticklabels=['Tidak Diabetes', 'Diabetes'])
plt.xlabel('Label Prediksi', fontsize=12)
plt.ylabel('Label Sebenarnya', fontsize=12)
plt.title('Confusion Matrix - Model A (Tanpa Batasan)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()


# In[7]:


# ========================================
# 7. MODEL B - DECISION TREE DENGAN PRUNING
# ========================================
print("\n" + "="*60)
print("MODEL B: DECISION TREE DENGAN PRUNING")
print("="*60)

# Latih model dengan batasan untuk mencegah overfitting
model_B = DecisionTreeClassifier(
    max_depth=4,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42
)
model_B.fit(X_train, y_train)

# Prediksi
y_train_pred_B = model_B.predict(X_train)
y_test_pred_B = model_B.predict(X_test)

# Evaluasi
print("\n--- EVALUASI MODEL B ---")
print("\n>>> Performa pada Data TRAINING <<<")
print(classification_report(y_train, y_train_pred_B))
train_acc_B = (y_train == y_train_pred_B).sum() / len(y_train)
print(f"Akurasi Training: {train_acc_B:.4f}")

print("\n>>> Performa pada Data TESTING <<<")
print(classification_report(y_test, y_test_pred_B))
test_acc_B = (y_test == y_test_pred_B).sum() / len(y_test)
print(f"Akurasi Testing: {test_acc_B:.4f}")

print(f"\n>>> Generalisasi Model <<<")
print(f"Perbedaan Akurasi (Train - Test): {train_acc_B - test_acc_B:.4f}")
print(f"Kedalaman Pohon: {model_B.get_depth()}")
print(f"Jumlah Daun: {model_B.get_n_leaves()}")

# Confusion Matrix Model B
cm_B = confusion_matrix(y_test, y_test_pred_B)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_B, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Tidak Diabetes', 'Diabetes'],
            yticklabels=['Tidak Diabetes', 'Diabetes'])
plt.xlabel('Label Prediksi', fontsize=12)
plt.ylabel('Label Sebenarnya', fontsize=12)
plt.title('Confusion Matrix - Model B (Dengan Pruning)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()


# In[8]:


# ========================================
# 8. PERBANDINGAN MODEL A vs MODEL B
# ========================================
print("\n" + "="*60)
print("PERBANDINGAN MODEL A vs MODEL B")
print("="*60)

comparison_df = pd.DataFrame({
    'Metrik': ['Akurasi Training', 'Akurasi Testing', 'Selisih Akurasi', 
               'Kedalaman Pohon', 'Jumlah Daun'],
    'Model A (Overfit)': [train_acc_A, test_acc_A, train_acc_A - test_acc_A,
                          model_A.get_depth(), model_A.get_n_leaves()],
    'Model B (Pruned)': [train_acc_B, test_acc_B, train_acc_B - test_acc_B,
                         model_B.get_depth(), model_B.get_n_leaves()]
})

print("\n", comparison_df.to_string(index=False))

# Visualisasi perbandingan akurasi
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Akurasi
models = ['Model A\n(Overfit)', 'Model B\n(Pruned)']
train_accs = [train_acc_A, train_acc_B]
test_accs = [test_acc_A, test_acc_B]

x = np.arange(len(models))
width = 0.35

bars1 = ax[0].bar(x - width/2, train_accs, width, label='Training', color='coral', alpha=0.8)
bars2 = ax[0].bar(x + width/2, test_accs, width, label='Testing', color='steelblue', alpha=0.8)

ax[0].set_ylabel('Akurasi', fontsize=12)
ax[0].set_title('Perbandingan Akurasi Model', fontsize=13, fontweight='bold')
ax[0].set_xticks(x)
ax[0].set_xticklabels(models)
ax[0].legend()
ax[0].set_ylim([0.6, 1.0])
ax[0].grid(axis='y', alpha=0.3)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax[0].text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=10)

# Plot 2: Kompleksitas
metrics = ['Kedalaman', 'Jumlah Daun']
model_A_vals = [model_A.get_depth(), model_A.get_n_leaves()]
model_B_vals = [model_B.get_depth(), model_B.get_n_leaves()]

x2 = np.arange(len(metrics))
bars3 = ax[1].bar(x2 - width/2, model_A_vals, width, label='Model A', color='coral', alpha=0.8)
bars4 = ax[1].bar(x2 + width/2, model_B_vals, width, label='Model B', color='steelblue', alpha=0.8)

ax[1].set_ylabel('Nilai', fontsize=12)
ax[1].set_title('Perbandingan Kompleksitas Model', fontsize=13, fontweight='bold')
ax[1].set_xticks(x2)
ax[1].set_xticklabels(metrics)
ax[1].legend()
ax[1].grid(axis='y', alpha=0.3)

for bars in [bars3, bars4]:
    for bar in bars:
        height = bar.get_height()
        ax[1].text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.show()


# In[9]:


# ========================================
# 9. VISUALISASI POHON KEPUTUSAN (MODEL B)
# ========================================
print("\n" + "="*60)
print("VISUALISASI POHON KEPUTUSAN - MODEL B")
print("="*60)

plt.figure(figsize=(25, 15))
plot_tree(model_B,
          feature_names=X.columns,
          class_names=['Tidak Diabetes', 'Diabetes'],
          filled=True,
          rounded=True,
          fontsize=10)
plt.title("Visualisasi Pohon Keputusan Model B (max_depth=4)", 
          fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.show()


# In[ ]:


# ========================================
# 10. FEATURE IMPORTANCE
# ========================================
print("\n" + "="*60)
print("ANALISIS FEATURE IMPORTANCE")
print("="*60)

# Dapatkan nilai pentingnya fitur
importances = model_B.feature_importances_

# Buat DataFrame
feature_importance_df = pd.DataFrame({
    'Fitur': X.columns,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

print("\n--- Ranking Feature Importance ---")
print(feature_importance_df.to_string(index=False))

# Visualisasi Feature Importance
plt.figure(figsize=(10, 6))
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(feature_importance_df)))
bars = plt.barh(feature_importance_df['Fitur'], feature_importance_df['Importance'], color=colors)
plt.xlabel('Nilai Importance', fontsize=12)
plt.ylabel('Fitur', fontsize=12)
plt.title('Feature Importance - Model Decision Tree', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()

for i, (importance, fitur) in enumerate(zip(feature_importance_df['Importance'], 
                                             feature_importance_df['Fitur'])):
    plt.text(importance + 0.005, i, f'{importance:.4f}', 
             va='center', fontsize=10)

plt.tight_layout()
plt.show()


# In[ ]:


# ========================================
# 11. KURVA ROC
# ========================================
print("\n" + "="*60)
print("KURVA ROC")
print("="*60)

# Dapatkan probabilitas prediksi
y_pred_proba_A = model_A.predict_proba(X_test)[:, 1]
y_pred_proba_B = model_B.predict_proba(X_test)[:, 1]

# Hitung ROC curve
fpr_A, tpr_A, _ = roc_curve(y_test, y_pred_proba_A)
fpr_B, tpr_B, _ = roc_curve(y_test, y_pred_proba_B)

# Hitung AUC
auc_A = roc_auc_score(y_test, y_pred_proba_A)
auc_B = roc_auc_score(y_test, y_pred_proba_B)

print(f"\nAUC Model A: {auc_A:.4f}")
print(f"AUC Model B: {auc_B:.4f}")

# Plot ROC Curve
plt.figure(figsize=(10, 7))
plt.plot(fpr_A, tpr_A, color='red', lw=2, label=f'Model A (AUC = {auc_A:.3f})')
plt.plot(fpr_B, tpr_B, color='blue', lw=2, label=f'Model B (AUC = {auc_B:.3f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=2, label='Random Guess')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (FPR)', fontsize=12)
plt.ylabel('True Positive Rate (TPR)', fontsize=12)
plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
plt.legend(loc="lower right", fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# In[ ]:


# ========================================
# 12. INTERPRETASI ATURAN POHON
# ========================================
print("\n" + "="*60)
print("INTERPRETASI ATURAN POHON KEPUTUSAN")
print("="*60)

# Ambil beberapa aturan dari pohon
from sklearn.tree import export_text

tree_rules = export_text(model_B, feature_names=list(X.columns))
print("\n--- Aturan Pohon Keputusan (Model B) ---")
print(tree_rules)


# In[ ]:


# ========================================
# 13. SIMPAN MODEL TERBAIK
# ========================================
print("\n" + "="*60)
print("MENYIMPAN MODEL")
print("="*60)

# Pilih model terbaik (Model B)
best_model = model_B

# Simpan model
joblib.dump(best_model, 'diabetes_model.pkl')
print("\n✓ Model berhasil disimpan sebagai 'diabetes_model.pkl'")

# Simpan juga scaler info untuk normalisasi (jika diperlukan di Flask)
model_info = {
    'feature_names': list(X.columns),
    'model': best_model,
    'accuracy': test_acc_B,
    'auc': auc_B
}
joblib.dump(model_info, 'diabetes_model_info.pkl')
print("✓ Informasi model disimpan sebagai 'diabetes_model_info.pkl'")


# In[ ]:


# ========================================
# 14. TEST PREDIKSI MANUAL
# ========================================
print("\n" + "="*60)
print("TEST PREDIKSI MANUAL")
print("="*60)

# Contoh data pasien baru
sample_data = pd.DataFrame({
    'Pregnancies': [6],
    'Glucose': [148],
    'BloodPressure': [72],
    'SkinThickness': [35],
    'Insulin': [125],
    'BMI': [33.6],
    'DiabetesPedigreeFunction': [0.627],
    'Age': [50]
})

print("\n--- Data Pasien ---")
print(sample_data)

# Prediksi
prediction = best_model.predict(sample_data)
prediction_proba = best_model.predict_proba(sample_data)

print("\n--- Hasil Prediksi ---")
print(f"Prediksi Kelas: {prediction[0]} ({'Diabetes' if prediction[0] == 1 else 'Tidak Diabetes'})")
print(f"Probabilitas Tidak Diabetes: {prediction_proba[0][0]:.2%}")
print(f"Probabilitas Diabetes: {prediction_proba[0][1]:.2%}")

print("\n" + "="*60)
print("ANALISIS SELESAI!")
print("="*60)
print("\nModel terbaik: Model B (Decision Tree dengan Pruning)")
print(f"Akurasi Testing: {test_acc_B:.4f}")
print(f"AUC Score: {auc_B:.4f}")
print("\nModel siap untuk diintegrasikan ke aplikasi Flask!")
print("="*60)

