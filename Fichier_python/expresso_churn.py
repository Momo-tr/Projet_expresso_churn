"""
Expresso Churn Prediction — Fichier unique
Lancer avec : streamlit run expresso_churn.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
import warnings

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Expresso Churn Prediction",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .hero-header {
        background: linear-gradient(135deg, #1A1A2E 0%, #16213E 50%, #0F3460 100%);
        padding: 2.5rem 2rem; border-radius: 16px; margin-bottom: 2rem;
        text-align: center; box-shadow: 0 8px 32px rgba(0,0,0,0.2);
    }
    .hero-header h1 { color: #FF6B2B; font-size: 2.4rem; font-weight: 800; margin: 0; }
    .hero-header p  { color: #CBD5E1; font-size: 1.05rem; margin: 0.5rem 0 0; }

    .result-card { padding: 1.8rem; border-radius: 14px; text-align: center;
                   box-shadow: 0 4px 20px rgba(0,0,0,0.1); margin-bottom: 1rem; }
    .churn-card    { background: linear-gradient(135deg, #FF6B2B, #E94560); color: white; }
    .no-churn-card { background: linear-gradient(135deg, #06B6D4, #0891B2); color: white; }
    .result-card h2 { font-size: 2rem; margin: 0 0 0.3rem; font-weight: 800; }
    .result-card h3 { font-size: 1.2rem; margin: 0; font-weight: 600; opacity: 0.9; }
    .result-card p  { font-size: 0.9rem; margin: 0.5rem 0 0; opacity: 0.85; }

    .metric-box {
        background: white; border-radius: 12px; padding: 1.2rem; text-align: center;
        box-shadow: 0 2px 12px rgba(0,0,0,0.07); border-left: 4px solid #FF6B2B;
    }
    .section-title {
        color: #1A1A2E; font-size: 1.15rem; font-weight: 700;
        border-bottom: 2px solid #FF6B2B; padding-bottom: 0.4rem; margin: 1.5rem 0 1rem;
    }
    .badge-high   { background:#FEE2E2; color:#B91C1C; padding:3px 10px; border-radius:20px; font-size:.8rem; font-weight:600; }
    .badge-medium { background:#FEF3C7; color:#92400E; padding:3px 10px; border-radius:20px; font-size:.8rem; font-weight:600; }
    .badge-low    { background:#D1FAE5; color:#065F46; padding:3px 10px; border-radius:20px; font-size:.8rem; font-weight:600; }

    .stButton > button {
        background: linear-gradient(135deg, #FF6B2B, #E94560) !important;
        color: white !important; border: none !important; border-radius: 10px !important;
        padding: 0.75rem 2.5rem !important; font-size: 1.1rem !important;
        font-weight: 700 !important; width: 100%;
        box-shadow: 0 4px 15px rgba(255,107,43,0.4) !important;
    }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #1A1A2E 0%, #0F3460 100%); }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown li { color: #CBD5E1 !important; }
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3 { color: #FF6B2B !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# ENTRAÎNEMENT DU MODÈLE (exécuté une seule fois et mis en cache)
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def train_and_load_model():
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.impute import SimpleImputer

    # ── Données
    DATA_PATH = "../Dataset/Expresso_churn_dataset.csv"
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
    else:
        np.random.seed(42)
        n = 40000
        regions = ['DAKAR', 'THIES', 'SAINT-LOUIS', 'ZIGUINCHOR', 'DIOURBEL',
                   'LOUGA', 'FATICK', 'KOLDA', 'MATAM', 'KAFFRINE',
                   'KAOLACK', 'KEDOUGOU', 'SEDHIOU', 'TAMBACOUNDA']
        tenure_vals = ['D 3-6 month', 'E 6-9 month', 'F 9-12 month',
                       'G 12-15 month', 'H 15-18 month', 'I 18-21 month',
                       'J 21-24 month', 'K > 24 month']
        top_packs = ['Data', 'Voice', 'Mixt', 'On-net', 'IVR',
                     'International', 'allnet_call', 'data_7days', 'sms_pack']

        df = pd.DataFrame({
            'REGION':        np.random.choice(regions, n),
            'TENURE':        np.random.choice(tenure_vals, n),
            'MONTANT':       np.random.exponential(5000, n).round(2),
            'FREQUENCE_RECH':np.random.poisson(8, n).astype(float),
            'REVENUE':       np.random.exponential(3000, n).round(2),
            'ARPU_SEGMENT':  np.random.exponential(2000, n).round(2),
            'FREQUENCE':     np.random.poisson(10, n).astype(float),
            'DATA_VOLUME':   np.random.exponential(500, n).round(2),
            'ON_NET':        np.random.exponential(200, n).round(2),
            'ORANGE':        np.random.exponential(50, n).round(2),
            'TIGO':          np.random.exponential(30, n).round(2),
            'ZONE1':         np.random.exponential(10, n).round(2),
            'ZONE2':         np.random.exponential(5, n).round(2),
            'MRG':           np.random.choice(['YES', 'NO'], n, p=[0.05, 0.95]),
            'TOP_PACK':      np.random.choice(top_packs, n),
            'FREQ_TOP_PACK': np.random.poisson(5, n).astype(float),
        })

        # Valeurs manquantes artificielles
        for col in ['MONTANT', 'FREQUENCE_RECH', 'REVENUE', 'DATA_VOLUME',
                    'ON_NET', 'ORANGE', 'TIGO', 'FREQ_TOP_PACK']:
            df.loc[np.random.random(n) < 0.08, col] = np.nan

        # Cible
        churn_prob = (
            0.05
            + (df['MONTANT'].fillna(0) < 1000) * 0.15
            + (df['FREQUENCE'].fillna(0) < 3)  * 0.20
            + (df['REVENUE'].fillna(0)  < 500)  * 0.10
            + df['TENURE'].isin(['D 3-6 month', 'E 6-9 month']) * 0.15
        ).clip(0, 0.85)
        df['CHURN'] = (np.random.random(n) < churn_prob).astype(int)

    # ── Prétraitement
    df = df.drop(columns=[c for c in df.columns
                          if 'user_id' in c.lower() or c.lower() == 'id'],
                 errors='ignore')
    df = df.drop_duplicates()

    TARGET = 'CHURN'
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()

    num_imputer = SimpleImputer(strategy='median')
    X[num_cols] = num_imputer.fit_transform(X[num_cols])

    cat_imputer = None
    if cat_cols:
        cat_imputer = SimpleImputer(strategy='most_frequent')
        X[cat_cols] = cat_imputer.fit_transform(X[cat_cols])

    for col in num_cols:
        X[col] = X[col].clip(X[col].quantile(0.01), X[col].quantile(0.99))

    encoders = {}
    for col in cat_cols:
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le

    feature_info = {
        'num_cols': num_cols, 'cat_cols': cat_cols,
        'encoders': encoders, 'num_imputer': num_imputer,
        'cat_imputer': cat_imputer, 'feature_names': X.columns.tolist()
    }

    # ── Entraînement
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=150, max_depth=12, min_samples_leaf=5,
        class_weight='balanced', random_state=42, n_jobs=-1)
    model.fit(X_train_s, y_train)

    y_pred  = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'auc':      roc_auc_score(y_test, y_proba),
        'churn_rate': float(y.mean()),
        'n_samples': len(df)
    }

    importances = pd.Series(model.feature_importances_,
                            index=X.columns).sort_values(ascending=False)

    return model, scaler, feature_info, metrics, importances


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📡 Expresso Churn")
    st.markdown("---")

    with st.spinner("Entraînement du modèle..."):
        model, scaler, feature_info, metrics, importances = train_and_load_model()

    st.success("✅ Modèle prêt !")
    st.markdown(f"""
### 📊 Performance du modèle
| Métrique | Score |
|----------|-------|
| Accuracy | **{metrics['accuracy']:.3f}** |
| ROC-AUC  | **{metrics['auc']:.3f}** |
| Taux churn | **{metrics['churn_rate']:.1%}** |
| Échantillons | **{metrics['n_samples']:,}** |

### ℹ️ À propos
Prédiction de désabonnement pour les clients **Expresso Telecom**.

🇸🇳 Sénégal · 🇲🇷 Mauritanie

### 🗂️ Données
Placez `Train.csv` dans le même dossier pour utiliser les vraies données Zindi.
""")


# ─────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <h1>📡 Expresso Churn Prediction</h1>
    <p>Prédisez la probabilité de désabonnement d'un client en temps réel</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# ONGLETS
# ─────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🔍 Prédiction", "📊 Analyse du modèle"])

# ══════════════════════════════════════════════════════════════
# TAB 1 — PRÉDICTION
# ══════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-title">📝 Informations du client</div>',
                unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**👤 Profil & Localisation**")
        REGION = st.selectbox("Région", [
            'DAKAR', 'THIES', 'SAINT-LOUIS', 'ZIGUINCHOR', 'DIOURBEL',
            'LOUGA', 'FATICK', 'KOLDA', 'MATAM', 'KAFFRINE',
            'KAOLACK', 'KEDOUGOU', 'SEDHIOU', 'TAMBACOUNDA'])
        TENURE = st.selectbox("Ancienneté", [
            'D 3-6 month', 'E 6-9 month', 'F 9-12 month',
            'G 12-15 month', 'H 15-18 month', 'I 18-21 month',
            'J 21-24 month', 'K > 24 month'])
        MRG      = st.selectbox("Client MRG ?", ['NO', 'YES'])
        TOP_PACK = st.selectbox("Pack principal", [
            'Data', 'Voice', 'Mixt', 'On-net', 'IVR',
            'International', 'allnet_call', 'data_7days', 'sms_pack'])

    with col2:
        st.markdown("**💰 Données financières**")
        MONTANT       = st.number_input("Montant rechargé (FCFA)", 0.0, 500000.0, 5000.0, 500.0)
        REVENUE       = st.number_input("Revenu mensuel (FCFA)",   0.0, 500000.0, 3000.0, 100.0)
        ARPU_SEGMENT  = st.number_input("ARPU Segment (FCFA)",     0.0, 200000.0, 1500.0, 100.0)
        FREQUENCE_RECH= st.number_input("Fréquence rechargement",  0, 200, 8, 1)

    with col3:
        st.markdown("**📊 Données d'usage**")
        FREQUENCE    = st.number_input("Fréquence d'appels",       0, 500, 10, 1)
        DATA_VOLUME  = st.number_input("Volume data (Mo)",         0.0, 50000.0, 500.0, 50.0)
        ON_NET       = st.number_input("Minutes On-Net",           0.0, 10000.0, 200.0, 10.0)
        ORANGE       = st.number_input("Minutes vers Orange",      0.0, 5000.0, 50.0, 5.0)
        TIGO         = st.number_input("Minutes vers Tigo",        0.0, 5000.0, 30.0, 5.0)
        ZONE1        = st.number_input("Appels Zone 1",            0.0, 2000.0, 10.0, 1.0)
        ZONE2        = st.number_input("Appels Zone 2",            0.0, 2000.0, 5.0, 1.0)
        FREQ_TOP_PACK= st.number_input("Fréquence Top Pack",       0, 100, 5, 1)

    st.markdown("---")
    _, btn_col, _ = st.columns([1, 2, 1])
    with btn_col:
        predict_btn = st.button("🔍 Prédire le Churn", use_container_width=True)

    # ── Prédiction
    if predict_btn:
        input_data = {
            'REGION': REGION, 'TENURE': TENURE,
            'MONTANT': MONTANT, 'FREQUENCE_RECH': float(FREQUENCE_RECH),
            'REVENUE': REVENUE, 'ARPU_SEGMENT': ARPU_SEGMENT,
            'FREQUENCE': float(FREQUENCE), 'DATA_VOLUME': DATA_VOLUME,
            'ON_NET': ON_NET, 'ORANGE': ORANGE, 'TIGO': TIGO,
            'ZONE1': ZONE1, 'ZONE2': ZONE2,
            'MRG': MRG, 'TOP_PACK': TOP_PACK,
            'FREQ_TOP_PACK': float(FREQ_TOP_PACK),
        }

        try:
            # Prétraitement de l'entrée
            df_in = pd.DataFrame([input_data])
            cat_cols   = feature_info['cat_cols']
            encoders   = feature_info['encoders']
            feat_names = feature_info['feature_names']

            for col in cat_cols:
                if col in df_in.columns:
                    le  = encoders.get(col)
                    val = str(df_in[col].iloc[0])
                    df_in[col] = le.transform([val])[0] if le and val in le.classes_ else 0

            for col in feat_names:
                if col not in df_in.columns:
                    df_in[col] = 0
            df_in = df_in[feat_names]

            X_scaled   = scaler.transform(df_in)
            prediction = model.predict(X_scaled)[0]
            proba      = model.predict_proba(X_scaled)[0]
            churn_prob = proba[1]

            # ── Résultat principal
            st.markdown('<div class="section-title">🎯 Résultat</div>',
                        unsafe_allow_html=True)
            r1, r2, r3 = st.columns([2, 1, 1])

            with r1:
                if prediction == 1:
                    st.markdown(f"""
                    <div class="result-card churn-card">
                        <h2>⚠️ RISQUE DE CHURN</h2>
                        <h3>Probabilité : {churn_prob:.1%}</h3>
                        <p>Ce client est susceptible de se désabonner.<br>
                        Une action de rétention est recommandée.</p>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-card no-churn-card">
                        <h2>✅ CLIENT FIDÈLE</h2>
                        <h3>Probabilité de rester : {proba[0]:.1%}</h3>
                        <p>Ce client a peu de risque de se désabonner.<br>
                        Continuez à l'engager avec des offres adaptées.</p>
                    </div>""", unsafe_allow_html=True)

            with r2:
                st.markdown(f"""
                <div class="metric-box">
                    <div style="font-size:2rem;font-weight:800;color:#FF6B2B">{churn_prob:.1%}</div>
                    <div style="color:#64748B;font-size:.9rem;margin-top:.3rem">Prob. Churn</div>
                </div>""", unsafe_allow_html=True)

            with r3:
                risk  = "Élevé"  if churn_prob > 0.7 else ("Moyen" if churn_prob > 0.4 else "Faible")
                badge = "badge-high" if churn_prob > 0.7 else ("badge-medium" if churn_prob > 0.4 else "badge-low")
                st.markdown(f"""
                <div class="metric-box">
                    <div style="font-size:1.5rem;font-weight:800">
                        <span class="{badge}">{risk}</span>
                    </div>
                    <div style="color:#64748B;font-size:.9rem;margin-top:.8rem">Niveau de risque</div>
                </div>""", unsafe_allow_html=True)

            # ── Jauge + recommandations
            st.markdown('<div class="section-title">📊 Score de risque & Recommandations</div>',
                        unsafe_allow_html=True)
            g1, g2 = st.columns(2)

            with g1:
                fig, ax = plt.subplots(figsize=(6, 2))
                fig.patch.set_facecolor('#F8F9FA')
                ax.set_facecolor('#F8F9FA')
                for start, end, color in zip([0, 0.4, 0.7], [0.4, 0.7, 1.0],
                                              ['#10B981', '#F59E0B', '#EF4444']):
                    ax.barh(0, end-start, left=start, height=0.5,
                            color=color, alpha=0.25, edgecolor='none')
                ax.barh(0, churn_prob, height=0.45, color='#FF6B2B',
                        alpha=0.9, edgecolor='white', linewidth=1.5)
                ax.axvline(churn_prob, color='#1A1A2E', linewidth=2.5, alpha=0.8)
                ax.text(churn_prob, 0.35, f'{churn_prob:.1%}',
                        ha='center', va='bottom', fontsize=13,
                        fontweight='bold', color='#1A1A2E')
                ax.set_xlim(0, 1)
                ax.set_ylim(-0.4, 0.7)
                ax.set_xticks([0, 0.4, 0.7, 1.0])
                ax.set_xticklabels(['0%', '40%', '70%', '100%'])
                ax.set_yticks([])
                for spine in ['top', 'right', 'left']:
                    ax.spines[spine].set_visible(False)
                ax.set_title("Jauge de risque de churn", fontsize=11,
                             fontweight='bold', color='#1A1A2E', pad=8)
                st.pyplot(fig)
                plt.close()

            with g2:
                if churn_prob > 0.7:
                    st.error("""🔴 **Risque élevé — Action immédiate**
- Contacter le client dans les 48h
- Offre de fidélisation personnalisée
- Bonus de recharge ou réduction
- Assigner un conseiller dédié""")
                elif churn_prob > 0.4:
                    st.warning("""🟡 **Risque modéré — Surveiller**
- Envoi d'une offre promotionnelle ciblée
- Pack adapté à l'usage du client
- Suivi planifié dans 2 semaines""")
                else:
                    st.success("""🟢 **Risque faible — Client fidèle**
- Programme de fidélité / points de récompense
- Proposition d'upgrade de service
- Encourager le parrainage""")

            with st.expander("📋 Données saisies"):
                st.dataframe(pd.DataFrame([input_data]).T.rename(columns={0: 'Valeur'}),
                             use_container_width=True)

        except Exception as e:
            st.error(f"❌ Erreur : {e}")


# ══════════════════════════════════════════════════════════════
# TAB 2 — ANALYSE DU MODÈLE
# ══════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-title">🏆 Importance des features (Top 15)</div>',
                unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    top15 = importances.head(15)
    colors = ['#FF6B2B' if i < 3 else '#0F3460' for i in range(len(top15))]
    top15.sort_values().plot(kind='barh', ax=ax, color=colors[::-1], edgecolor='white')
    ax.set_title("Importance des variables dans le modèle Random Forest",
                 fontsize=13, fontweight='bold', color='#1A1A2E')
    ax.set_xlabel("Importance", fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.patch.set_facecolor('#F8F9FA')
    ax.set_facecolor('#F8F9FA')
    st.pyplot(fig)
    plt.close()

    st.markdown('<div class="section-title">📋 Tableau des importances</div>',
                unsafe_allow_html=True)
    imp_df = importances.reset_index()
    imp_df.columns = ['Feature', 'Importance']
    imp_df['Importance (%)'] = (imp_df['Importance'] * 100).round(2)
    imp_df.index = range(1, len(imp_df) + 1)
    st.dataframe(imp_df[['Feature', 'Importance (%)']].head(16), use_container_width=True)


# ─────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center;color:#94A3B8;font-size:0.85rem;padding:1rem 0'>
    📡 <strong>Expresso Churn Prediction</strong> — Défi Zindi · Sénégal & Mauritanie
</div>
""", unsafe_allow_html=True)
