"""Optional Streamlit playground. Run: python -m streamlit run app.py."""
import tempfile
from pathlib import Path
import streamlit as st
from demo import run,save
from operators import NEURONS
from activations import ACTIVATIONS

st.set_page_config(page_title='ESODA-FNN | Architecture Playground',layout='wide')
st.title('ESODA-FNN Architecture & Interpretability Playground')
st.caption('Educational reconstruction of Applied Soft Computing (2021) · DOI 10.1016/j.asoc.2021.107829')
st.info('Architecture selection uses warm-up labels only. The centered decision mode yields equivalent boundaries across monotone output activations; the selected activation is not necessarily uniquely optimal.')
with st.sidebar:
    dataset=st.selectbox('Synthetic dataset',['rings','corners','moons']);drift=st.selectbox('Drift',['gradual','abrupt','static']);gamma=st.slider('SODA granularity γ',2,9,6);seed=st.number_input('Seed',min_value=0,value=42,step=1);psi=st.select_slider('RLS forgetting factor',options=[.09,.8,.9,.95,.99,1.],value=.99);mode=st.selectbox('Decision convention',['centered','sign']);search=st.selectbox('Search protocol',['random','exhaustive']);regularize=st.checkbox('Offline Bolasso',True);fixed=st.checkbox('Force architecture (skip selection)');architecture=(st.selectbox('Logical neuron',NEURONS),st.selectbox('Output activation',ACTIVATIONS)) if fixed else None;submit=st.button('Run educational stream',type='primary')
if submit or 'run_result' not in st.session_state:
    with st.spinner('Training and evaluating the stream…'):
        r=run(dataset=dataset,seed=int(seed),drift=drift,gamma=float(gamma),decision_mode=mode,search=search,forgetting=psi,regularize=regularize,architecture=architecture)
        with tempfile.TemporaryDirectory() as tmp:
            save(r,tmp);figures={p.name:p.read_bytes() for p in Path(tmp).glob('*.png')};data={p.name:p.read_bytes() for p in Path(tmp).glob('*.csv')}
        st.session_state.run_result=(r,figures,data)
r,figures,data=st.session_state.run_result;m=r['model'];s=r['summary'];st.caption(f"Displayed run: {s['dataset']} / {s['drift']} / seed {s['seed']} / γ={s['gamma']} / ψ={s['forgetting']}")
cols=st.columns(4);cols[0].metric('Selected pair',f"{m.neuron} + {m.activation}");cols[1].metric('Online accuracy',f"{s['online_accuracy']:.1%}",f"{100*(s['online_accuracy']-s['static_accuracy']):+.1f} pp vs frozen");cols[2].metric('Initial active rules',s['initial_rules']);cols[3].metric('Final active rules',s['final_rules'])
if s['covariance_cap_events']:st.warning(f"Numerical covariance clipping occurred {s['covariance_cap_events']} times.")
if m.bolasso_fallback:st.warning('No neuron reached consensus; the best-supported neuron was retained as a fallback.')
tabs=st.tabs(['Architecture search','Performance','SODA & Bolasso','Fuzzy rule evolution','Local explanation','Exports'])
with tabs[0]:
    st.image(figures['architecture_grid.png']);st.image(figures['stochastic_search.png']);st.image(figures['candidate_boundaries.png']);st.image(figures['neuron_surfaces.png']);st.dataframe(m.search_results);st.caption('Zero draws: diagnostic only. Ties among sampled candidates use first occurrence.')
with tabs[1]:st.image(figures['accuracy.png']);st.dataframe(r['history'])
with tabs[2]:st.image(figures['soda_geometry.png']);st.image(figures['bolasso.png']);st.image(figures['rule_count.png'])
with tabs[3]:
    st.image(figures['memberships.png']);st.image(figures['rule_change.png']);st.image(figures['persistent_rules.png']);st.code(m.show_rules(),language=None)
    i=st.slider('Saved rule snapshot',0,len(r['snapshots'])-1,len(r['snapshots'])-1);snapshot=r['snapshots'][i];st.caption(f"Post-update sample {snapshot['t']}");st.dataframe([{'ID':rr['id'],'center':str(rr['center'].round(3)),'sigma':str(rr['sigma'].round(3)),'coefficient':rr['coefficient'],'support':rr['support']} for rr in snapshot['rules']])
with tabs[4]:st.image(figures['local_explanation.png']);st.write({k:v for k,v in r['local'].items() if k not in ('ids','activations','coefficients','contributions')});st.caption('Contributions exactly sum to the latent linear score, not the nonlinear output.')
with tabs[5]:
    for name,value in data.items():st.download_button(name,value,file_name=name,mime='text/csv')
