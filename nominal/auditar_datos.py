from pathlib import Path
import io, json, hashlib, importlib.util, xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parent
P=BASE/'datos_opensim'
OUT=BASE/'auditoria'; OUT.mkdir(exist_ok=True)
FIG=BASE/'figuras'; FIG.mkdir(parents=True,exist_ok=True)
EX=['cierre_apertura_mano','posicion_mesa','puno_gancho','puno_recto']
NAMES=['Apertura y cierre','Posición mesa','Puño gancho','Puño recto']
PHASE={'completo':(0,5),'cierre':(.5,2),'apertura':(2.7,4.5)}
JCOL='jerk_normalizado_menor_es_mas_suave'

def read_motion(path):
    lines=path.read_text(encoding='utf-8-sig').splitlines()
    n=next(i for i,x in enumerate(lines) if x.strip()=='endheader')
    return pd.read_csv(io.StringIO('\n'.join(lines[n+1:])),sep=r'\s+')

def jerk(x,t,sg):
    L=np.linalg.norm(np.diff(x,axis=0),axis=1).sum()
    if L<1e-6:return np.nan
    if sg:x=savgol_filter(x,21,3,axis=0)
    for _ in range(3): x=np.gradient(x,t,axis=0,edge_order=2)
    return (t[-1]-t[0])**5/L**2*np.trapezoid((x*x).sum(axis=1),t)

root=ET.parse(P/'mano_rehabilitacion.osim').getroot()
counts={k:len(root.find('.//'+k+'/objects')) for k in ['BodySet','JointSet','ForceSet','MarkerSet']}
coords={x.attrib['name']:np.fromstring(x.findtext('range'),sep=' ') for x in root.findall('.//Coordinate')}
counts['coordenadas']=len(coords)
summary=[]; roms=[]; tips=[]; allrows=[]; profiles={}; positions={}
for exc,name in zip(EX,NAMES):
    D=P/'resultados_cinematicos'/exc
    q=pd.read_csv(D/'angulos_grados.csv'); m=pd.read_csv(D/'marcadores_3d.csv')
    mot=read_motion(P/'ejercicios_fase3'/f'{exc}.mot')
    r=pd.read_csv(D/'rom.csv'); s=pd.read_csv(D/'resumen_cinematico.csv')
    mus=pd.read_csv(D/'longitudes_musculares_m.csv')
    t=q.time.to_numpy(); profiles[exc]=q; positions[exc]=m
    val=q.drop(columns='time').to_numpy(); marks=m.drop(columns='time').to_numpy()
    md=np.max(np.abs(q.to_numpy()-mot[q.columns].to_numpy()))
    romerr=max(abs(q[c].max()-q[c].min()-r.set_index('coordenada').loc[c,'rom_grados']) for c in q.columns[1:])
    v=np.gradient(val,t,axis=0,edge_order=2); a=np.gradient(v,t,axis=0,edge_order=2)
    vfile=pd.read_csv(D/'velocidades_articulares_grados_s.csv')
    afile=pd.read_csv(D/'aceleraciones_articulares_grados_s2.csv')
    verr=np.max(np.abs(v-vfile[q.columns[1:]].to_numpy()))
    aerr=np.max(np.abs(a-afile[q.columns[1:]].to_numpy()))
    residual={'velocidad_media_m_s':0.,'velocidad_max_m_s':0.,'longitud_real_m':0.,'longitud_directa_m':0.,'eficiencia_trayectoria':0.,'J_SG':0.,'J_sin_filtro':0.}
    nan_mismatch=0
    for _,row in s.iterrows():
        lo,hi=PHASE[row.fase]; sel=(t>=lo-1e-8)&(t<=hi+1e-8)
        x=m[[f'{row.marcador}_{k}' for k in 'xyz']].to_numpy()[sel]; tt=t[sel]
        delta=np.linalg.norm(np.diff(x,axis=0),axis=1); speed=delta/np.diff(tt)
        L=delta.sum(); direct=np.linalg.norm(x[-1]-x[0])
        vals={'velocidad_media_m_s':speed.mean(),'velocidad_max_m_s':speed.max(),'longitud_real_m':L,'longitud_directa_m':direct,'eficiencia_trayectoria':direct/L if L>1e-8 and direct>1e-8 else np.nan,'J_SG':jerk(x,tt,True),'J_sin_filtro':jerk(x,tt,False)}
        for key,value in vals.items():
            ref=row[JCOL if key.startswith('J_') else key]
            if np.isfinite(value) and np.isfinite(ref):residual[key]=max(residual[key],float(abs(value-ref)))
            elif np.isnan(value)!=np.isnan(ref):nan_mismatch+=1
    bounds=[]
    for c in q.columns[1:]:
        limits=np.rad2deg(coords[c]); actual=q[c].to_numpy()
        if actual.min()<limits[0]-1e-6 or actual.max()>limits[1]+1e-6:bounds.append(c)
    detail={'ejercicio':exc,'muestras':len(q),'duracion_s':float(t[-1]-t[0]),'dt_min_s':float(np.diff(t).min()),'dt_max_s':float(np.diff(t).max()),'coordenadas_activas':int((r.rom_grados>1e-6).sum()),'error_angulos_mot_max_grados':float(md),'error_ROM_max_grados':float(romerr),'error_velocidad_angular_max':float(verr),'error_aceleracion_angular_max':float(aerr),'valores_no_finitos_q_xyz':int((~np.isfinite(val)).sum()+(~np.isfinite(marks)).sum()),'limites_articulares_excedidos':bounds,'longitud_muscular_min_m':float(mus.iloc[:,1:].min().min()),'longitud_muscular_max_m':float(mus.iloc[:,1:].max().max()),'residuos_max_metrica':residual,'nan_mismatch':nan_mismatch,'RMSE_disponible':int(s.error_rmse_referencia_m.notna().sum())}
    summary.append(detail)
    roms.append(r.assign(ejercicio=exc)); allrows.append(s.assign(ejercicio=exc))
    tips.append(s[s.marcador.str.startswith('punta_')].assign(ejercicio=exc))
rom=pd.concat(roms,ignore_index=True); allm=pd.concat(allrows,ignore_index=True); tip=pd.concat(tips,ignore_index=True)
rom.to_csv(OUT/'rom_cuatro_ejercicios.csv',index=False)
tip.to_csv(OUT/'metricas_yemas_por_fase.csv',index=False)
allm.to_csv(OUT/'metricas_todos_marcadores.csv',index=False)
report={'modelo':counts,'ejercicios':summary,'total_muestras':sum(s['muestras'] for s in summary),'filas_ROM':len(rom),'filas_marcador_fase':len(allm),'filas_yema_fase':len(tip),'J_yemas_validos':int(tip[JCOL].notna().sum()),'eficiencias_yemas_validas':int(tip.eficiencia_trayectoria.notna().sum()),'RMSE_validos_todos':int(allm.error_rmse_referencia_m.notna().sum()),'hashes':{str(f.relative_to(P)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [P/'mano_rehabilitacion.osim',P/'mano_rehabilitacion_cinematica.osim']+[P/'ejercicios_fase3'/f'{e}.mot' for e in EX]},'entorno_auditoria':{'numpy':np.__version__,'pandas':pd.__version__,'scipy':__import__('scipy').__version__},'alcance':'Recalculo independiente de las tablas archivadas. No se reejecuto OpenSim ni se validaron pacientes.'}
(OUT/'auditoria.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','axes.labelcolor':'#233a50','text.color':'#233a50','xtick.color':'#233a50','ytick.color':'#233a50','pdf.fonttype':42})
colors=['#146b8a','#e58c31','#55824c','#94639d']
def save(fig,name):
    fig.savefig(FIG/f'{name}.pdf',bbox_inches='tight')
    fig.savefig(FIG/f'{name}.png',dpi=160,bbox_inches='tight');plt.close(fig)

fig,axs=plt.subplots(2,2,figsize=(10,6.3),sharex=True,sharey=True)
for ax,e,n in zip(axs.flat,EX,NAMES):
    q=profiles[e]
    for c,label,color in [('indice_mcp_flexion','MCP',colors[0]),('indice_pip_flexion','PIP',colors[1]),('indice_dip_flexion','DIP',colors[2])]:
        # Some model names omit flex suffix.
        col=c if c in q else c.replace('_flex','')
        ax.plot(q.time,q[col],label=label,color=color,lw=2)
    ax.axvspan(.5,2,color='#dfeef3',alpha=.7,zorder=-1);ax.axvspan(2.7,4.5,color='#f4e8d5',alpha=.6,zorder=-1)
    ax.set_title(n);ax.set_ylim(-4,100);ax.grid(alpha=.16);ax.set_xlabel('Tiempo (s)');ax.set_ylabel('Ángulo impuesto (°)')
axs[0,0].legend(ncol=3,fontsize=9);fig.tight_layout();save(fig,'perfiles_angulares')

selected=[c for c in profiles[EX[0]].columns[1:] if rom[rom.coordenada==c].rom_grados.max()>1e-6]
mat=rom.pivot(index='coordenada',columns='ejercicio',values='rom_grados').loc[selected,EX]
labels=[x.replace('_flex','').replace('menique','meñique').replace('_',' ').upper() for x in selected]
fig,ax=plt.subplots(figsize=(8.7,7));im=ax.imshow(mat,vmin=0,vmax=95,cmap='Blues',aspect='auto')
ax.set_xticks(range(4),NAMES,rotation=15,ha='right');ax.set_yticks(range(len(selected)),labels,fontsize=9)
for i in range(len(selected)):
    for j in range(4):
        x=mat.iloc[i,j];ax.text(j,i,f'{x:.0f}',ha='center',va='center',color='white' if x>55 else '#173248',fontsize=9)
fig.colorbar(im,ax=ax,label='ROM impuesto (°)',fraction=.04,pad=.04);fig.tight_layout();save(fig,'rom_comparado')

fig,axs=plt.subplots(1,2,figsize=(10,4.3))
for e,n,col in zip(EX,NAMES,colors):
    m=positions[e];t=m.time.to_numpy(); xyz=m[[f'punta_indice_{k}' for k in 'xyz']].to_numpy(); sel=(t>=.5)&(t<=2)
    ax=axs[0]; ax.plot(xyz[sel,0]*1000,xyz[sel,1]*1000,lw=2,color=col,label=n)
    xyzs=xyz[sel];tt=t[sel];spd=np.linalg.norm(np.diff(xyzs,axis=0),axis=1)/np.diff(tt)
    axs[1].plot((tt[1:]+tt[:-1])/2,spd,color=col,lw=2,label=n)
axs[0].set_xlabel('X global (mm)');axs[0].set_ylabel('Y global (mm)');axs[0].set_aspect('equal',adjustable='datalim');axs[0].set_title('Proyección XY de la punta del índice')
axs[1].set_xlabel('Tiempo (s)');axs[1].set_ylabel('Rapidez (m/s)');axs[1].set_title('Fase de ida: 0,5–2,0 s')
for ax in axs:ax.grid(alpha=.16)
axs[1].legend(fontsize=8);fig.tight_layout();save(fig,'trayectoria_velocidad')

# Spatial skeleton from the archived model markers. Same view and scale in all panels.
fig=plt.figure(figsize=(10,8))
allxyz=[]
for m in positions.values():
    row=m.iloc[200];allxyz.append(np.array([[row[f'{marker}_{k}'] for k in 'xyz'] for marker in ['centro_muneca','centro_palma']] if 'centro_muneca_x' in m else [[0,0,0]]))
for num,(e,n) in enumerate(zip(EX,NAMES),1):
    ax=fig.add_subplot(2,2,num,projection='3d');m=positions[e];r=m.iloc[200]
    # Markers have consistent names: muñeca and palm are located dynamically below.
    markers=sorted({x[:-2] for x in m.columns if x.endswith('_x')})
    palm=next(x for x in markers if 'palma' in x)
    for digit,col in zip(['pulgar','indice','medio','anular','menique'],['#b67e2f','#146b8a','#55824c','#94639d','#6b7785']):
        chain=[palm]+([f'mcp_{digit}',f'ip_{digit}',f'punta_{digit}'] if digit=='pulgar' else [f'mcp_{digit}',f'pip_{digit}',f'dip_{digit}',f'punta_{digit}'])
        xyz=np.array([[r[f'{c}_{k}']*1000 for k in 'xyz'] for c in chain])
        ax.plot(*xyz.T,'o-',color=col,lw=2,ms=3)
    allpoints=np.array([[r[f'{mk}_{k}']*1000 for k in 'xyz'] for mk in markers])
    center=allpoints.mean(axis=0); extent=125
    ax.set_xlim(-100,100);ax.set_ylim(-20,200);ax.set_zlim(-100,100)
    ax.view_init(elev=18,azim=-58);ax.set_title(n,pad=0);ax.set_xlabel('X (mm)',labelpad=0);ax.set_ylabel('Y (mm)',labelpad=0);ax.set_zlabel('Z (mm)',labelpad=0);ax.tick_params(labelsize=7,pad=0)
fig.subplots_adjust(left=.02,right=.98,bottom=.03,top=.97,wspace=.05,hspace=.08);save(fig,'posturas_modelo')
print(json.dumps(report,ensure_ascii=False,indent=2))
