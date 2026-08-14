from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent/'Figure6_reviewer_final'
p=np.load(root/'checkpoint_attribution_arrays.npz',allow_pickle=True)
print(p.files)
w=p['wavelength'].astype(float)
a=p['fold_spectral_absolute_ig'].astype(float)
targets=[str(x) for x in p['target_names']]
config={
'free_amino_acids':[(760,1000)],'caffeine':[(780,1000)],'water_extract':[(850,1000)],
'chlorophyll':[(510,610),(640,760)],'tea_polyphenols':[(500,660),(760,1000)]}
rows=[]
pop=np.median(a,axis=(0,2))
for i,t in enumerate(targets):
    y=pop[i]
    idx=np.argsort(y)[-10:][::-1]
    band=np.zeros_like(w,dtype=bool)
    for lo,hi in config[t]:
        band|=(w>=lo)&(w<=hi)
    rows.append({'target':t,'peak_nm':w[idx[0]],'top10_min_nm':w[idx].min(),'top10_max_nm':w[idx].max(),'share_inside_percent':100*y[band].sum()/y.sum(),'share_outside_percent':100*y[~band].sum()/y.sum()})
frame=pd.DataFrame(rows)
print(frame.to_string(index=False))
frame.to_csv(root/'spectral_band_compliance_audit.csv',index=False)


