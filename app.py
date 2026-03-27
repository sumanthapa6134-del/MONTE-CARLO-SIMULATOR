import streamlit as st
import numpy as np
import scipy.stats as stats
import pandas as pd
import math
import plotly.express as px
import plotly.graph_objects as go
from numba import njit, prange

# --- Numba-optimized truncated generators ---
@njit(parallel=True)
def generate_truncated_normal(mean, std_dev, lower, upper, size):
    samples = np.empty(size)
    for i in prange(size):
        while True:
            val = np.random.normal(mean, std_dev)
            if val >= lower and val <= upper:
                samples[i] = val
                break
    return samples

@njit(parallel=True)
def generate_truncated_uniform(low, high, lower, upper, size):
    samples = np.empty(size)
    for i in prange(size):
        while True:
            val = np.random.uniform(low, high)
            if val >= lower and val <= upper:
                samples[i] = val
                break
    return samples

@njit(parallel=True)
def generate_truncated_triangular(left, mode, right, lower, upper, size):
    samples = np.empty(size)
    for i in prange(size):
        while True:
            val = np.random.triangular(left, mode, right)
            if val >= lower and val <= upper:
                samples[i] = val
                break
    return samples

@njit(parallel=True)
def generate_truncated_lognormal(mean, std_dev, lower, upper, size):
    samples = np.empty(size)
    for i in prange(size):
        while True:
            val = np.random.lognormal(mean, std_dev)
            if val >= lower and val <= upper:
                samples[i] = val
                break
    return samples

@njit(parallel=True)
def generate_truncated_poisson(lam, lower, upper, size):
    samples = np.empty(size)
    for i in prange(size):
        while True:
            val = np.random.poisson(lam)
            if val >= lower and val <= upper:
                samples[i] = val
                break
    return samples

@njit(parallel=True)
def generate_truncated_discrete(p_success, lower, upper, size):
    samples = np.empty(size)
    for i in prange(size):
        while True:
            val = 1.0 if np.random.random() < p_success else 0.0
            if val >= lower and val <= upper:
                samples[i] = val
                break
    return samples

# --- Helper Functions ---
def generate_samples(dist_type, params, size):
    l_bound = params['trunc_lower']
    u_bound = params['trunc_upper']

    if dist_type == 'normal':
        return generate_truncated_normal(params['mean'], params['std_dev'], l_bound, u_bound, size)
    elif dist_type == 'uniform':
        return generate_truncated_uniform(params['min'], params['max'], l_bound, u_bound, size)
    elif dist_type == 'triangular':
        return generate_truncated_triangular(params['min'], params['mode'], params['max'], l_bound, u_bound, size)
    elif dist_type == 'lognormal':
        return generate_truncated_lognormal(params['mean'], params['std_dev'], l_bound, u_bound, size)
    elif dist_type == 'poisson':
        return generate_truncated_poisson(params['lambda'], l_bound, u_bound, size)
    elif dist_type == 'discrete':
        return generate_truncated_discrete(params['p_success'], l_bound, u_bound, size)
    return np.array([])

def run_simulation(variables, formula, num_iterations):
    variable_data = {}
    for var in variables:
        variable_data[var['name']] = generate_samples(var['type'], var['params'], num_iterations)
    
    try:
        eval_env = {"np": np, "math": math}
        eval_env.update(variable_data)
        safe_formula = formula.replace("math.", "np.")
        results = eval(safe_formula, {"__builtins__": None}, eval_env)
        
        if not isinstance(results, np.ndarray):
            results = np.full(num_iterations, float(results))
        return results, variable_data
    except Exception as e:
        st.error(f"Error evaluating formula: {e}")
        return None, None

def init_session_state():
    if 'variables' not in st.session_state:
        st.session_state.variables = []
    if 'results' not in st.session_state:
        st.session_state.results = None
    if 'var_data' not in st.session_state:
        st.session_state.var_data = None

def add_variable(name, dist_type, params):
    st.session_state.variables.append({
        'name': name,
        'type': dist_type,
        'params': params
    })

def remove_variable(index):
    st.session_state.variables.pop(index)

# --- Streamlit Application ---
def main():
    st.set_page_config(page_title="Monte Carlo Simulator", page_icon="🎲", layout="wide")
    init_session_state()
    
    st.title("🎲 MONTE CARLO SIMULATOR")
    st.markdown("#### PAS080MSRTE019")
    st.markdown("Define your variables, input your formula, run the simulation, and perform Exploratory Data Analysis (EDA).")

    # --- SIDEBAR (Inputs) ---
    st.sidebar.header("1. Define Variables")
    
    # Form to add a new variable
    with st.sidebar.expander("➕ Add a New Variable", expanded=True):
        name = st.text_input("Variable Name", value=f"Var{len(st.session_state.variables)+1}")
        dist_type = st.selectbox("Distribution Type", ['normal', 'uniform', 'triangular', 'lognormal', 'poisson', 'discrete'])
        
        params = {}
        if dist_type == 'normal':
            params['mean'] = st.number_input("Mean", value=0.0)
            params['std_dev'] = st.number_input("Standard Deviation", value=1.0, min_value=1e-9)
        elif dist_type == 'uniform':
            params['min'] = st.number_input("Minimum", value=0.0)
            params['max'] = st.number_input("Maximum", value=1.0)
        elif dist_type == 'triangular':
            params['min'] = st.number_input("Minimum", value=0.0)
            params['mode'] = st.number_input("Mode", value=0.5)
            params['max'] = st.number_input("Maximum", value=1.0)
        elif dist_type == 'lognormal':
            params['mean'] = st.number_input("Mu (Mean of log)", value=0.0)
            params['std_dev'] = st.number_input("Sigma (Std Dev of log)", value=1.0, min_value=1e-9)
        elif dist_type == 'poisson':
            params['lambda'] = st.number_input("Lambda", value=1.0, min_value=0.0)
        elif dist_type == 'discrete':
            params['p_success'] = st.number_input("P(Success) (0-1)", value=0.5, min_value=0.0, max_value=1.0)
            
        use_truncation = st.checkbox("Apply Truncation Limits")
        if use_truncation:
            trunc_lower = st.number_input("Lower Bound", value=-1e9)
            trunc_upper = st.number_input("Upper Bound", value=1e9)
            params['trunc_lower'] = trunc_lower
            params['trunc_upper'] = trunc_upper
        else:
            params['trunc_lower'] = -np.inf
            params['trunc_upper'] = np.inf
            
        if st.button("Add Variable", use_container_width=True):
            valid = True
            if dist_type == 'uniform' and params['min'] >= params['max']:
                st.error("Min must be less than Max")
                valid = False
            elif dist_type == 'triangular' and not (params['min'] <= params['mode'] <= params['max']):
                st.error("Condition must be met: Min <= Mode <= Max")
                valid = False
                
            if valid:
                add_variable(name, dist_type, params)
                st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.subheader("Current Variables")
    if not st.session_state.variables:
        st.sidebar.info("No variables added yet.")
    else:
        for i, v in enumerate(st.session_state.variables):
            col1, col2 = st.sidebar.columns([4, 1])
            col1.write(f"**{v['name']}** ({v['type']})")
            if col2.button("❌", key=f"del_{i}"):
                remove_variable(i)
                st.rerun()


    # --- MAIN AREA ---
    st.header("2. Simulation Setup")
    col1, col2 = st.columns([3, 1])
    
    with col1:
        default_formula = " + ".join([v['name'] for v in st.session_state.variables]) if st.session_state.variables else ""
        formula = st.text_input("Mathematical Formula", value=default_formula, help="Use standard python math logic using your variable names. E.g. A * B + 10")
    with col2:
        num_iterations = st.number_input("Number of iterations", min_value=100, max_value=10000000, value=10000, step=1000)

    if st.button("🚀 Run Simulation", type="primary", use_container_width=True):
        if not st.session_state.variables:
            st.warning("Please add at least one variable.")
        elif not formula:
            st.warning("Please enter a formula.")
        else:
            with st.spinner(f"Running {num_iterations} Monte Carlo iterations..."):
                results, var_data = run_simulation(st.session_state.variables, formula, num_iterations)
                if results is not None:
                    st.session_state.results = results
                    st.session_state.var_data = var_data
                    st.success("Simulation Complete!")

    # --- EXPLORATORY DATA ANALYSIS (EDA) ---
    if st.session_state.results is not None:
        st.markdown("---")
        st.header("3. Exploratory Data Analysis (EDA)")
        
        results = st.session_state.results
        var_data = st.session_state.var_data
        
        df = pd.DataFrame(var_data)
        df['Final_Output'] = results
        
        mean_val = np.mean(results)
        std_val = np.std(results)
        median_val = np.median(results)
        try:
            mode_val = stats.mode(results, keepdims=True).mode[0]
        except:
            mode_val = "N/A"
            
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        m_col1.metric("Mean", f"{mean_val:.4f}")
        m_col2.metric("Median", f"{median_val:.4f}")
        m_col3.metric("Mode", f"{mode_val}" if isinstance(mode_val, str) else f"{mode_val:.4f}")
        m_col4.metric("Std Dev", f"{std_val:.4f}")

        tab1, tab2, tab3, tab4 = st.tabs(["📊 PDF & CDF", "📉 Interactive Features", "📝 Edit Raw Data", "💾 Download"])
        
        with tab1:
            st.markdown("### Probability Density Function & Cumulative Distribution Function")
            st.markdown("These charts are interactive. You can hover to see labels, highlight areas, and use the top-right toolbar to download the chart as an image.")
            
            use_log_pdf = st.checkbox("Show Log Base 10 PDF")
            
            if use_log_pdf:
                pdf_data = np.log10(results[results > 0])
                x_title = "Log10(Value)"
                title_suffix = " (Log10 Scale)"
            else:
                pdf_data = results
                x_title = "Value"
                title_suffix = ""
            
            # PDF Plotly Chart
            fig_pdf = go.Figure()
            if len(pdf_data) > 0:
                fig_pdf.add_trace(go.Histogram(x=pdf_data, histnorm='probability density', name='Histogram', marker_color='skyblue', opacity=0.7))
                try:
                    kde = stats.gaussian_kde(pdf_data)
                    x_range = np.linspace(min(pdf_data), max(pdf_data), 500)
                    fig_pdf.add_trace(go.Scatter(x=x_range, y=kde(x_range), mode='lines', name='PDF (KDE)', line=dict(color='red', width=2)))
                except:
                    pass
            else:
                st.warning("No positive values available for Log10 PDF.")

            fig_pdf.update_layout(title=f"Probability Density Function (PDF){title_suffix}", xaxis_title=x_title, yaxis_title="Density", barmode='overlay')
            st.plotly_chart(fig_pdf, use_container_width=True)
            
            # CDF Plotly Chart
            sorted_results = np.sort(results)
            y_cdf = np.arange(1, len(sorted_results) + 1) / len(sorted_results)
            fig_cdf = go.Figure()
            fig_cdf.add_trace(go.Scatter(x=sorted_results, y=y_cdf, mode='lines', name='CDF', line=dict(color='green', width=2)))
            
            # Add percentile lines
            percentiles = {25: '25th', 50: '50th', 75: '75th', 95: '95th'}
            for p, label in percentiles.items():
                p_val = np.percentile(results, p)
                fig_cdf.add_vline(x=p_val, line_dash="dash", line_color="gray", opacity=0.7)
                fig_cdf.add_annotation(x=p_val, y=p/100, text=f"{label} ({p_val:.2f})", showarrow=True, arrowhead=1, ax=-40 if p > 50 else 40, ay=0)
                
            fig_cdf.update_layout(title="Cumulative Distribution Function (CDF)", xaxis_title="Value", yaxis_title="Cumulative Probability")
            st.plotly_chart(fig_cdf, use_container_width=True)
            
        with tab2:
            st.markdown("### Customized Interactive Barcharts & Scatterplots")
            cols_sel = st.columns(2)
            x_axis = cols_sel[0].selectbox("X-Axis (Variable)", options=df.columns)
            y_axis = cols_sel[1].selectbox("Y-Axis (Variable)", options=df.columns, index=len(df.columns)-1)
            
            chart_type = st.radio("Chart Type", ["Scatter Plot", "Bar Chart", "Box Plot"], horizontal=True)
            
            if chart_type == "Scatter Plot":
                fig_custom = px.scatter(df, x=x_axis, y=y_axis, opacity=0.6, title=f"{y_axis} vs {x_axis}")
            elif chart_type == "Bar Chart":
                # For bar chart, maybe aggregate or just plot first N items if too many
                if len(df) > 1000:
                    st.warning("Bar chart is limited to the first 1000 samples to maintain performance.")
                    fig_custom = px.bar(df.head(1000), x=x_axis, y=y_axis, title=f"Bar Chart (First 1000): {y_axis} via {x_axis}")
                else:
                    fig_custom = px.bar(df, x=x_axis, y=y_axis, title=f"Bar Chart: {y_axis} via {x_axis}")
            else:
                fig_custom = px.box(df, y=y_axis, title=f"Box Plot of {y_axis}")
                
            fig_custom.update_layout(hovermode="closest")
            st.plotly_chart(fig_custom, use_container_width=True)
            
        with tab3:
            st.markdown("### Edit Output Results")
            st.info("You can perform edits on the output results matrix directly here:")
            edited_df = st.data_editor(df, num_rows="dynamic", use_container_width=True)
            
        with tab4:
            st.markdown("### Download Data")
            st.success("Your simulation results are ready to be exported.")
            csv_data = edited_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Results as CSV",
                data=csv_data,
                file_name='monte_carlo_results_eda.csv',
                mime='text/csv',
                use_container_width=True
            )

if __name__ == "__main__":
    main()
