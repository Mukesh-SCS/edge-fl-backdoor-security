"""
Streamlit UI for Backdoor Attacks in Federated Edge Learning
Interactive demonstration of FL security threats and defenses
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import time
from datetime import datetime

from src.config import Config
from src.main import run_one, set_seed

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="FL Backdoor Security Demo",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM STYLING ====================
st.markdown("""
<style>
    .main-header {
        font-size: 2.5em;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 10px;
    }
    .section-header {
        font-size: 1.8em;
        font-weight: bold;
        color: #1f77b4;
        border-bottom: 3px solid #1f77b4;
        padding-bottom: 10px;
        margin-top: 20px;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .alert-danger {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
        padding: 10px;
        margin: 10px 0;
    }
    .alert-success {
        background-color: #e8f5e9;
        border-left: 4px solid #4caf50;
        padding: 10px;
        margin: 10px 0;
    }
    .alert-info {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
        padding: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# ==================== TITLE ====================
st.markdown('<div class="main-header">🔒 Federated Learning Backdoor Security Demo</div>', 
            unsafe_allow_html=True)
st.markdown(
    "**Interactive demonstration of backdoor attacks and defenses in federated edge learning**",
    unsafe_allow_html=False
)
st.markdown("---")

# ==================== SESSION STATE INITIALIZATION ====================
if "experiment_results" not in st.session_state:
    st.session_state.experiment_results = []
if "comparison_df" not in st.session_state:
    st.session_state.comparison_df = None


# ==================== SIDEBAR: CONFIGURATION ====================
st.sidebar.markdown('<div class="section-header">⚙️ Configuration</div>', unsafe_allow_html=True)

# Federated Learning Parameters
st.sidebar.markdown("### 🌐 Federated Learning")
rounds = st.sidebar.slider("Communication Rounds", 5, 50, 20, 5)
num_clients = st.sidebar.slider("Total Clients", 5, 50, 20, 5)
clients_per_round = st.sidebar.slider("Clients per Round", 2, num_clients, min(10, num_clients), 1)
local_epochs = st.sidebar.slider("Local Epochs", 1, 10, 5, 1)
batch_size = st.sidebar.selectbox("Batch Size", [16, 32, 64])
learning_rate = st.sidebar.number_input("Learning Rate", 0.001, 0.1, 0.01, 0.001)

# Data Distribution
st.sidebar.markdown("### 📊 Data Distribution")
data_type = st.sidebar.radio("Data Distribution", ["IID (Homogeneous)", "Non-IID (Heterogeneous)"])
iid = data_type == "IID (Homogeneous)"
if not iid:
    noniid_shards = st.sidebar.slider("Shards per Client", 1, 5, 2)
else:
    noniid_shards = 2

# Attack Configuration
st.sidebar.markdown("### 🎯 Attack Configuration")
attack_type = st.sidebar.selectbox("Attack Type", ["None", "Backdoor"])
if attack_type == "Backdoor":
    num_malicious = st.sidebar.slider("Malicious Clients", 1, num_clients // 2, 1)
    poison_frac = st.sidebar.slider("Poison Fraction", 0.1, 1.0, 0.3, 0.1)
    target_label = st.sidebar.slider("Target Label", 0, 9, 0)
    trigger_size = st.sidebar.slider("Trigger Size (pixels)", 1, 10, 4)
else:
    num_malicious = 0
    poison_frac = 0.0
    target_label = 0
    trigger_size = 4

# Defense Selection
st.sidebar.markdown("### 🛡️ Defense Mechanism")
defense_type = st.sidebar.selectbox(
    "Defense Strategy",
    ["FedAvg (No Defense)", "Median", "Trimmed Mean", "Krum"]
)
defense_map = {
    "FedAvg (No Defense)": "fedavg",
    "Median": "median",
    "Trimmed Mean": "trimmed_mean",
    "Krum": "krum"
}
defense = defense_map[defense_type]

if defense == "trimmed_mean":
    trim_ratio = st.sidebar.slider("Trim Ratio (β)", 0.1, 0.4, 0.2, 0.05)
else:
    trim_ratio = 0.2

if defense == "krum":
    f_byzantine = st.sidebar.slider("Byzantine Tolerance (f)", 1, max(1, num_malicious), 
                                   min(num_malicious, num_clients // 2 - 1))
else:
    f_byzantine = 1

# Seed
seed = st.sidebar.number_input("Random Seed", 0, 1000, 42, 1)

# Device Note
st.sidebar.markdown("---")
st.sidebar.markdown("### 💻 Device Settings")
st.sidebar.info("""
⚙️ **Running on CPU** (Most compatible)

Experiments will run on CPU. If you have a CUDA-enabled GPU and PyTorch with CUDA support, you can modify the code to use "cuda" for faster execution.

**Estimated time per experiment:**
- Quick (5-10 rounds): 2-5 minutes
- Standard (20 rounds): 5-15 minutes
""")

# ==================== MAIN CONTENT TABS ====================
tab1, tab2, tab3, tab4 = st.tabs(["🚀 Run Experiment", "📊 Results", "🔍 Comparison", "📚 Information"])

# ==================== TAB 1: RUN EXPERIMENT ====================
with tab1:
    st.markdown('<div class="section-header">🚀 Run Single Experiment</div>', 
                unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📋 Current Configuration")
        config_summary = {
            "Rounds": rounds,
            "Total Clients": num_clients,
            "Clients/Round": clients_per_round,
            "Local Epochs": local_epochs,
            "Batch Size": batch_size,
            "Learning Rate": learning_rate,
            "Data Type": "IID" if iid else "Non-IID",
            "Attack": attack_type,
            "Malicious Clients": num_malicious if attack_type == "Backdoor" else "N/A",
            "Poison Ratio": f"{poison_frac:.1%}" if attack_type == "Backdoor" else "N/A",
            "Defense": defense_type,
        }
        
        config_df = pd.DataFrame(list(config_summary.items()), columns=["Parameter", "Value"])
        config_df['Value'] = config_df['Value'].astype(str)
        st.dataframe(config_df, width='stretch', hide_index=True)
    
    with col2:
        st.markdown("### ℹ️ Configuration Details")
        st.info(f"""
        **Scenario:** {num_malicious} {'malicious' if attack_type == 'Backdoor' else 'honest'} client(s) out of {num_clients} total clients
        
        **Defense Strategy:** {defense_type}
        
        **Goal:** Train global model for {rounds} rounds while evaluating attack success and defense effectiveness
        """)
    
    # Run button
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col2:
        run_button = st.button("▶️ Run Experiment", key="run_button", use_container_width=False)
    
    if run_button:
        with st.spinner("⏳ Running experiment... This may take a few minutes"):
            try:
                # Create config
                cfg = Config(
                    seed=seed,
                    device="cpu",  # CPU is more compatible; change to "cuda" if CUDA is available
                    out_dir="results",
                    rounds=rounds,
                    num_clients=num_clients,
                    clients_per_round=clients_per_round,
                    local_epochs=local_epochs,
                    batch_size=batch_size,
                    lr=learning_rate,
                    momentum=0.9,
                    iid=iid,
                    data_dir="data",
                    non_iid_shards_per_client=noniid_shards,
                    attack=attack_type.lower().replace(" ", ""),
                    num_malicious=num_malicious,
                    poison_frac=poison_frac,
                    target_label=target_label,
                    trigger_size=trigger_size,
                    trigger_value=1.0,
                    defense=defense,
                    trim_ratio=trim_ratio,
                    f_byzantine=f_byzantine,
                )
                
                # Run experiment
                history_df, run_name = run_one(cfg, save_csv_plot=True, quiet=False)
                
                # Store results
                st.session_state.experiment_results.append({
                    "name": run_name,
                    "config": cfg,
                    "history": history_df,
                    "timestamp": datetime.now(),
                })
                
                st.success("✅ Experiment completed successfully!")
                
                # Display key metrics
                st.markdown("### 📊 Final Metrics")
                final_row = history_df.iloc[-1]
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Clean Accuracy", f"{final_row['clean_acc']:.2%}", 
                             delta=f"{(final_row['clean_acc'] - history_df.iloc[0]['clean_acc']):.2%}")
                with col2:
                    st.metric("Attack Success Rate", f"{final_row['asr']:.2%}",
                             delta=f"{(final_row['asr'] - history_df.iloc[0]['asr']):.2%}")
                with col3:
                    st.metric("Backdoor Effectiveness", 
                             "🔴 High" if final_row['asr'] > 0.7 else "🟡 Medium" if final_row['asr'] > 0.3 else "🟢 Low")
                with col4:
                    st.metric("Defense Effectiveness",
                             "🟢 Strong" if final_row['asr'] < 0.15 else "🟡 Moderate" if final_row['asr'] < 0.5 else "🔴 Weak")
                
                # Plot convergence
                st.markdown("---")
                st.markdown("### 📈 Training Convergence")
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=history_df['round'], y=history_df['clean_acc'],
                    mode='lines+markers', name='Clean Accuracy',
                    line=dict(color='green', width=2)
                ))
                fig.add_trace(go.Scatter(
                    x=history_df['round'], y=history_df['asr'],
                    mode='lines+markers', name='Attack Success Rate',
                    line=dict(color='red', width=2)
                ))
                fig.update_layout(
                    title="Clean Accuracy vs Attack Success Rate Over Rounds",
                    xaxis_title="Communication Round",
                    yaxis_title="Accuracy / ASR",
                    hovermode='x unified',
                    height=400,
                    template="plotly_white"
                )
                st.plotly_chart(fig, width='stretch')
                
                # Metrics table
                st.markdown("### 📋 Round-by-Round Metrics")
                display_df = history_df.copy()
                display_df['round'] = display_df['round'].astype(str)
                display_df['clean_acc'] = display_df['clean_acc'].apply(lambda x: f"{x:.4f}")
                display_df['asr'] = display_df['asr'].apply(lambda x: f"{x:.4f}")
                st.dataframe(display_df, width='stretch', hide_index=True)
                
            except Exception as e:
                error_msg = str(e)
                
                # Provide helpful error messages
                if "CUDA" in error_msg or "cuda" in error_msg.lower():
                    st.error(f"""
                    ❌ **GPU/CUDA Error**
                    
                    The system tried to use CUDA but it's not properly configured.
                    
                    **Solution:** The app has been configured to use CPU (which is more compatible).
                    
                    Your experiment should now work. Please click "Run Experiment" again.
                    
                    **Note:** Running on CPU is slower but will work reliably.
                    - Quick demo (5-10 rounds): 2-5 minutes
                    - Full run (20 rounds): 5-15 minutes
                    """)
                else:
                    st.error(f"❌ Error running experiment: {error_msg}")
                
                with st.expander("📋 Full Error Details"):
                    st.exception(e)

# ==================== TAB 2: RESULTS ====================
with tab2:
    st.markdown('<div class="section-header">📊 Experiment Results</div>', 
                unsafe_allow_html=True)
    
    if not st.session_state.experiment_results:
        st.info("ℹ️ No experiments run yet. Go to the 'Run Experiment' tab to start.")
    else:
        # Select experiment
        exp_names = [exp["name"] for exp in st.session_state.experiment_results]
        selected_exp_idx = st.selectbox("Select Experiment", range(len(exp_names)), 
                                        format_func=lambda i: exp_names[i])
        
        selected_exp = st.session_state.experiment_results[selected_exp_idx]
        cfg = selected_exp["config"]
        history_df = selected_exp["history"]
        
        # Configuration info
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Rounds", cfg.rounds)
        with col2:
            st.metric("Total Clients", cfg.num_clients)
        with col3:
            st.metric("Malicious Clients", cfg.num_malicious)
        with col4:
            st.metric("Defense", cfg.defense.upper())
        
        st.markdown("---")
        
        # Metrics visualization
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📈 Clean Accuracy Trajectory")
            fig1 = go.Figure()
            fig1.add_trace(go.Scatter(
                x=history_df['round'], y=history_df['clean_acc'],
                mode='lines+markers', name='Clean Accuracy',
                fill='tozeroy', line=dict(color='green', width=3),
                marker=dict(size=8)
            ))
            fig1.update_layout(
                yaxis_title="Accuracy",
                xaxis_title="Round",
                height=400,
                template="plotly_white",
                showlegend=False
            )
            st.plotly_chart(fig1, width='stretch')
        
        with col2:
            st.markdown("### 🎯 Attack Success Rate Trajectory")
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=history_df['round'], y=history_df['asr'],
                mode='lines+markers', name='ASR',
                fill='tozeroy', line=dict(color='red', width=3),
                marker=dict(size=8)
            ))
            fig2.update_layout(
                yaxis_title="ASR",
                xaxis_title="Round",
                height=400,
                template="plotly_white",
                showlegend=False
            )
            st.plotly_chart(fig2, width='stretch')
        
        # Combined metrics
        st.markdown("### 📊 Combined View: Attack vs Defense")
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=history_df['round'], y=history_df['clean_acc'],
            mode='lines+markers', name='Clean Accuracy',
            line=dict(color='green', width=2)
        ))
        fig3.add_trace(go.Scatter(
            x=history_df['round'], y=history_df['asr'],
            mode='lines+markers', name='Attack Success Rate',
            line=dict(color='red', width=2)
        ))
        fig3.update_layout(
            title="Defense Effectiveness: Clean Accuracy vs Attack Success",
            xaxis_title="Communication Round",
            yaxis_title="Accuracy / ASR",
            hovermode='x unified',
            height=450,
            template="plotly_white"
        )
        st.plotly_chart(fig3, width='stretch')
        
        # Summary statistics
        st.markdown("---")
        st.markdown("### 📈 Summary Statistics")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        final_clean = history_df['clean_acc'].iloc[-1]
        final_asr = history_df['asr'].iloc[-1]
        max_asr = history_df['asr'].max()
        avg_clean = history_df['clean_acc'].mean()
        
        with col1:
            st.metric("Final Clean Acc", f"{final_clean:.4f}")
        with col2:
            st.metric("Final ASR", f"{final_asr:.4f}")
        with col3:
            st.metric("Max ASR", f"{max_asr:.4f}")
        with col4:
            st.metric("Avg Clean Acc", f"{avg_clean:.4f}")
        with col5:
            reduction = (max_asr - final_asr) / max_asr * 100 if max_asr > 0 else 0
            st.metric("ASR Reduction", f"{reduction:.1f}%")
        
        # Download results
        st.markdown("---")
        csv = history_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Results as CSV",
            data=csv,
            file_name=f"{selected_exp['name']}.csv",
            mime="text/csv"
        )

# ==================== TAB 3: COMPARISON ====================
with tab3:
    st.markdown('<div class="section-header">🔍 Multi-Experiment Comparison</div>', 
                unsafe_allow_html=True)
    
    if len(st.session_state.experiment_results) < 2:
        st.info("ℹ️ Run at least 2 experiments to compare results.")
    else:
        st.markdown("### 📊 Compare Defenses and Attack Configurations")
        
        # Create comparison dataframe
        comparison_data = []
        for exp in st.session_state.experiment_results:
            cfg = exp["config"]
            history = exp["history"]
            final_row = history.iloc[-1]
            
            comparison_data.append({
                "Experiment": exp["name"],
                "Defense": cfg.defense,
                "Attack": cfg.attack,
                "Malicious": cfg.num_malicious,
                "Final Clean Acc": final_row['clean_acc'],
                "Final ASR": final_row['asr'],
                "Max ASR": history['asr'].max(),
                "Avg Clean Acc": history['clean_acc'].mean(),
                "Data Type": "IID" if cfg.iid else "Non-IID"
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Comparison table
        st.markdown("#### Results Table")
        display_comp = comparison_df.copy()
        display_comp['Malicious'] = display_comp['Malicious'].astype(str)
        for col in ['Final Clean Acc', 'Final ASR', 'Max ASR', 'Avg Clean Acc']:
            display_comp[col] = display_comp[col].apply(lambda x: f"{x:.4f}")
        st.dataframe(display_comp, width='stretch', hide_index=True)
        
        st.markdown("---")
        
        # Visualization
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Defense Comparison: Final ASR")
            fig_asr = px.bar(comparison_df, x='Defense', y='Final ASR', 
                            color='Final ASR',
                            color_continuous_scale='Reds',
                            title="Attack Success Rate by Defense")
            fig_asr.update_layout()
            st.plotly_chart(fig_asr, use_container_width=True)
        
        with col2:
            st.markdown("#### Clean Accuracy Comparison")
            fig_acc = px.bar(comparison_df, x='Defense', y='Final Clean Acc',
                            color='Final Clean Acc',
                            color_continuous_scale='Greens',
                            title="Final Clean Accuracy by Defense")
            fig_acc.update_layout()
            st.plotly_chart(fig_acc, use_container_width=True)
        
        # Scatter plot: Accuracy vs ASR
        st.markdown("#### Trade-off Analysis: Accuracy vs Security")
        fig_tradeoff = px.scatter(comparison_df, x='Final Clean Acc', y='Final ASR',
                                 color='Defense', size='Malicious',
                                 hover_data=['Attack', 'Data Type'],
                                 title="Security-Utility Trade-off",
                                 labels={'Final Clean Acc': 'Final Clean Accuracy',
                                        'Final ASR': 'Final Attack Success Rate'})
        fig_tradeoff.update_layout()
        st.plotly_chart(fig_tradeoff, use_container_width=True)

# ==================== TAB 4: INFORMATION ====================
with tab4:
    st.markdown('<div class="section-header">📚 Project Information</div>', 
                unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🎯 About This Project
        
        This project demonstrates **backdoor attacks** in **federated learning** systems and evaluates
        lightweight defense mechanisms suitable for edge AI environments.
        
        **Key Concepts:**
        - **Federated Learning (FL):** Distributed ML training across edge devices without sharing raw data
        - **Backdoor Attack:** Stealthy model poisoning that injects hidden behavior while maintaining accuracy
        - **Defenses:** Byzantine-robust aggregation methods (Median, Trimmed Mean, Krum)
        
        **Why It Matters:**
        Edge devices are untrusted and can be compromised. This project shows how malicious clients 
        can poison the global model and how defenses can mitigate the threat.
        """)
    
    with col2:
        st.markdown("""
        ### 🔬 Attack & Defense Methods
        
        **Backdoor Attack (BadNets-style):**
        1. Inject trigger pattern into subset of training data
        2. Relabel triggered samples to target class
        3. Train normally on remaining clean data
        4. Upload poisoned update to server
        
        **Defense Mechanisms:**
        - **FedAvg:** Baseline (no defense)
        - **Median:** Robust to 50% malicious clients
        - **Trimmed Mean:** Removes extreme values before averaging
        - **Krum:** Selects update closest to majority
        """)
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### 📊 Metrics Explained
        
        **Clean Accuracy**
        - Accuracy on normal test data (no trigger)
        - Should stay high (~97%+)
        
        **Attack Success Rate (ASR)**
        - % of triggered samples misclassified to target
        - High ASR = powerful backdoor
        - Low ASR = effective defense
        """)
    
    with col2:
        st.markdown("""
        ### 💡 Tips for Demo
        
        1. **See Attack Power:** Run FedAvg with backdoor
           - High ASR shows vulnerability
        
        2. **Test Defenses:** Try each defense with same attack
           - Compare ASR reduction
        
        3. **Explore Sensitivity:** Vary poison ratio
           - More poison = stronger attack
        """)
    
    with col3:
        st.markdown("""
        ### 📖 Research Paper
        
        **Title:** Backdoor Attacks in Federated Edge Learning:
        Analysis and Lightweight Defense Mechanisms
        
        **Author:** Mukesh Mani Tripathi
        **Institution:** Towson University
        **Course:** Network Security
        
        See `conference_101719.tex` for full paper.
        """)
    
    st.markdown("---")
    st.markdown("""
    ### 🔗 Project Structure
    
    ```
    src/
    ├── main.py                 # FL training loop
    ├── config.py              # Configuration dataclass
    ├── datasets/              # MNIST loading & IID/Non-IID split
    ├── models/                # SmallCNN architecture
    ├── clients/               # FLClient with local training
    ├── attacks/               # Backdoor poisoning
    ├── defenses/              # Aggregation methods (median, trimmed mean, krum)
    ├── server/                # Aggregator utilities
    └── utils/                 # Metrics & visualization
    ```
    
    ### 🚀 Quick Start
    
    1. **Install dependencies:** `pip install -r requirements.txt`
    2. **Run UI:** `streamlit run app.py`
    3. **Configure:** Use sidebar to set parameters
    4. **Run:** Click "Run Experiment" button
    5. **Analyze:** View results and comparisons
    """)

# ==================== FOOTER ====================
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; font-size: 0.9em;'>
    <p>🔒 <strong>Backdoor Attacks in Federated Edge Learning</strong></p>
    <p>Network Security Course | Towson University | 2026</p>
</div>
""", unsafe_allow_html=True)
