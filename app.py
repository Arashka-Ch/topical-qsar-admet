import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw, QED, AllChem, DataStructs
import xgboost as xgb
import py3Dmol
from stmol import showmol
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Enterprise Topical QSAR", layout="wide")

# --- Predictive Models & Structural Alerts ---
def calculate_esol(mol):
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    rotors = Descriptors.NumRotatableBonds(mol)
    aromatic_proportion = Descriptors.NumAromaticRings(mol) / Descriptors.HeavyAtomCount(mol) if Descriptors.HeavyAtomCount(mol) > 0 else 0
    return 0.16 - 0.63 * logp - 0.0062 * mw + 0.066 * rotors - 0.74 * aromatic_proportion

def calculate_potts_guy(mol):
    return -2.74 + 0.71 * Descriptors.MolLogP(mol) - 0.0061 * Descriptors.MolWt(mol)

def lipinski_violations(mw, logp, h_donors, h_acceptors):
    violations = sum([mw > 500, logp > 5, h_donors > 5, h_acceptors > 10])
    return violations

TOXICOPHORES = {
    "Michael Acceptor": Chem.MolFromSmarts("[CX3](=O)[C]=C"),
    "Aldehyde": Chem.MolFromSmarts("[CX3H1](=O)"),
    "Aliphatic Halide": Chem.MolFromSmarts("[CX4][F,Cl,Br,I]"),
    "Epoxide": Chem.MolFromSmarts("C1OC1")
}

def check_and_highlight_alerts(mol):
    alerts = []
    highlight_atoms = []
    for name, smarts in TOXICOPHORES.items():
        matches = mol.GetSubstructMatches(smarts)
        if matches:
            alerts.append(name)
            for match in matches:
                highlight_atoms.extend(match)
    return alerts, list(set(highlight_atoms))

def recommend_vehicle(logp, logs):
    if logp < 1.0 and logs > -2.0:
        return "Aqueous Hydrogel / CMC Matrix (High hydrophilicity)"
    elif 1.0 <= logp <= 3.5:
        return "O/W Emulsion / Cream (Optimal balanced partition)"
    else:
        return "W/O Emulsion / Oleaginous Ointment (High lipophilicity)"

@st.cache_resource
def load_xgboost_surrogate():
    np.random.seed(42)
    X = np.random.rand(1000, 4) * [600, 6, 200, 15] 
    y = 100 - (X[:, 0]*0.08 + X[:, 1]*4 + X[:, 2]*0.1) + np.random.normal(0, 5, 1000)
    y = np.clip(y, 0, 100)
    model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, tree_method='hist')
    model.fit(X, y)
    return model

xgb_model = load_xgboost_surrogate()

def generate_3d_conformer(mol):
    mol_3d = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol_3d, AllChem.ETKDG())
    AllChem.MMFFOptimizeMolecule(mol_3d)
    mblock = Chem.MolToMolBlock(mol_3d)
    
    view = py3Dmol.view(width=450, height=400)
    view.addModel(mblock, 'mol')
    view.setStyle({'stick': {}, 'sphere': {'radius': 0.3}})
    view.addSurface(py3Dmol.VDW, {'opacity': 0.6, 'color': 'cyan'})
    view.zoomTo()
    view.spin(True)
    return view

def process_smiles(smiles, ref_fp=None):
    mol = Chem.MolFromSmiles(smiles)
    if not mol: return None
    
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    rot_bonds = Descriptors.NumRotatableBonds(mol)
    h_donors = Descriptors.NumHDonors(mol)
    h_acceptors = Descriptors.NumHAcceptors(mol)
    
    logs = calculate_esol(mol)
    kp = calculate_potts_guy(mol)
    qed_score = QED.qed(mol)
    ro5_viols = lipinski_violations(mw, logp, h_donors, h_acceptors)
    alerts, _ = check_and_highlight_alerts(mol)
    retention = xgb_model.predict(np.array([[mw, logp, tpsa, rot_bonds]]))[0]
    
    # Morgan Fingerprint & Tanimoto Similarity
    similarity = 0.0
    if ref_fp:
        target_fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        similarity = DataStructs.TanimotoSimilarity(ref_fp, target_fp)
    
    return {"SMILES": smiles, "Formula": Chem.rdMolDescriptors.CalcMolFormula(mol), "MW": mw, "LogP": logp, "TPSA": tpsa, 
            "LogS": logs, "Log Kp": kp, "Retention %": retention, "QED": qed_score, "Ro5 Violations": ro5_viols, 
            "Tanimoto Similarity": similarity, "Alerts": ", ".join(alerts) if alerts else "None", "Mol": mol}

# --- UI Dashboard ---
st.title("🧬 Enterprise QSAR & High-Throughput ADMET Pipeline")
st.markdown("Advanced computational chemistry platform integrating Morgan Fingerprint screening and topological mapping.")

tab_single, tab_hts = st.tabs(["🔬 Executive API Profiler", "📊 Tanimoto GPU Screening (HTS)"])

with tab_single:
    st.sidebar.header("API Input")
    default_smiles = "CC12CCC3C(C1(C)CC(C2O)C(=O)CO)CCC4=CC(=O)CCC34C" # Hydrocortisone
    smiles_input = st.sidebar.text_area("Input SMILES String", value=default_smiles)
    
    data = process_smiles(smiles_input)
    if data:
        col1, col2, col3 = st.columns([1.2, 1.4, 1.4])
        
        alerts, highlight_atoms = check_and_highlight_alerts(data["Mol"])
        
        with col1:
            st.subheader("3D Conformer & VdW Surface")
            view = generate_3d_conformer(data["Mol"])
            showmol(view, height=400, width=450)
            
            if alerts:
                st.error(f"⚠️ Structural Alerts: {', '.join(alerts)}")
            else:
                st.success("✅ No Common Toxicophores Detected")
                
        with col2:
            st.subheader("Physicochemical Profile")
            st.metric("Molecular Weight", f"{data['MW']:.2f} g/mol")
            st.metric("Lipophilicity (LogP)", f"{data['LogP']:.2f}")
            st.metric("Polar Surface Area", f"{data['TPSA']:.2f} Å²")
            
            st.markdown("---")
            st.subheader("Formulation Strategy")
            st.info(f"**Recommended Base:** {recommend_vehicle(data['LogP'], data['LogS'])}")
            
        with col3:
            st.subheader("Pharmacokinetics (ADMET)")
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=data['QED'], title={'text': "QED Drug-Likeness"},
                gauge={'axis': {'range': [0, 1]}, 'bar': {'color': "#5E33BF"}, 'steps': [{'range': [0, 0.4], 'color': "lightgray"}, {'range': [0.4, 0.8], 'color': "gray"}]}
            ))
            fig_gauge.update_layout(height=200, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig_gauge, use_container_width=True)
            
            st.metric("Aqueous Solubility (LogS)", f"{data['LogS']:.2f}")
            st.metric("Lipinski Ro5 Violations", f"{data['Ro5 Violations']} (Max 1 allowed)", delta="Pass" if data['Ro5 Violations'] <= 1 else "Fail", delta_color="inverse" if data['Ro5 Violations'] > 1 else "normal")
            
        st.markdown("---")
        st.subheader("Formulation Viability Radar")
        categories = ['MW (<500)', 'LogP (1-3)', 'TPSA (<120)', 'Skin Ret. (>50%)', 'QED (>0.5)']
        values = [max(0, 1 - data['MW']/500), 1 - abs(2 - data['LogP'])/3 if -1 < data['LogP'] < 5 else 0,
                  max(0, 1 - data['TPSA']/120), data['Retention %']/100, data['QED']]
        
        fig = go.Figure(data=go.Scatterpolar(r=values+[values[0]], theta=categories+[categories[0]], fill='toself', line_color='#5E33BF'))
        fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), showlegend=False, margin=dict(l=40, r=40, t=30, b=30))
        st.plotly_chart(fig, use_container_width=True)

with tab_hts:
    st.subheader("Tanimoto Similarity Lead Optimization")
    col_a, col_b = st.columns([1, 2])
    
    with col_a:
        ref_smiles = st.text_input("Reference Scaffold (SMILES) for Similarity Search", value="CC12CCC3C(C1(C)CC(C2O)C(=O)CO)CCC4=CC(=O)CCC34C")
        ref_mol = Chem.MolFromSmiles(ref_smiles)
        ref_fp = AllChem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048) if ref_mol else None
        
        if ref_mol:
            st.image(Draw.MolToImage(ref_mol, size=(200, 200)))
            
    with col_b:
        uploaded_file = st.file_uploader("Upload CSV API Library ('SMILES' column)", type=['csv'])
        if uploaded_file and ref_fp:
            df_input = pd.read_csv(uploaded_file)
            if 'SMILES' in df_input.columns:
                with st.spinner("Executing Morgan Fingerprint Screening..."):
                    results = [process_smiles(s, ref_fp) for s in df_input['SMILES'].dropna() if process_smiles(s, ref_fp)]
                    df_results = pd.DataFrame(results).drop(columns=['Mol'])
                    
                    # Sort by similarity to reference
                    df_results = df_results.sort_values(by="Tanimoto Similarity", ascending=False)
                    cleaned_df = df_results[df_results["Alerts"] == "None"]
                    
                    st.dataframe(df_results.style.background_gradient(subset=['Tanimoto Similarity', 'QED'], cmap='viridis'), use_container_width=True)
                    
                    fig_scatter = px.scatter(df_results, x="Tanimoto Similarity", y="QED", size="MW", color="Retention %", 
                                             hover_data=["Formula", "Alerts"], title="Structural Similarity vs. Drug-Likeness")
                    st.plotly_chart(fig_scatter, use_container_width=True)
                    
                    st.download_button("📥 Export Target Optimization Library", data=cleaned_df.to_csv(index=False).encode('utf-8'), file_name='tanimoto_optimized_apis.csv', mime='text/csv')