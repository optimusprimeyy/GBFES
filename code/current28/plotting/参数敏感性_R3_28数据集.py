"""Plot frozen R3 sensitivity slices; no fitting or parameter selection."""
from pathlib import Path
import csv
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / '6.7_敏感性曲线数据.csv'
OUT = PROJECT / 'Figures' / 'sensitivity_R3'
OUT.mkdir(parents=True, exist_ok=True)
# Register the archived Times New Roman files without changing visual settings.
from matplotlib import font_manager
for font_path in sorted((PROJECT / 'fonts').glob('*.ttf')):
    font_manager.fontManager.addfont(str(font_path))
assert font_manager.FontProperties(fname=str(PROJECT / 'fonts/Times.ttf')).get_name() == 'Times New Roman'
with DATA.open(encoding='utf-8-sig', newline='') as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 38
for row in rows:
    assert int(row['n_datasets']) == 28 and int(row['n_seed_runs']) == 84
    recomputed = statistics.mean(float(row[f'seed{s}_dataset_macro']) for s in (42,43,44))
    assert abs(recomputed-float(row['macro_AUC_mean'])) < 1e-12

def series(name):
    selected = sorted((r for r in rows if r['curve']==name), key=lambda r: float(r['x']))
    return [float(r['x']) for r in selected], [100*float(r['macro_AUC_mean']) for r in selected]

plt.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix',
                     'font.size':19,'axes.labelsize':23,'xtick.labelsize':20,
                     'ytick.labelsize':20,'legend.fontsize':22,
                     'ps.fonttype':42,'pdf.fonttype':42,'axes.linewidth':1.1})
def canvas():
    fig,ax=plt.subplots(figsize=(7.2,5.8))
    ax.set_ylabel('Average AUC(%)')
    ax.set_ylim(50,101)
    ax.set_yticks(range(50,101,5))
    ax.grid(True,color='#DCDCDC',linewidth=1.1)
    ax.set_axisbelow(True)
    return fig,ax

def save(fig,name):
    fig.tight_layout(pad=0.7)
    fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight',pad_inches=0.06)
    plt.close(fig)

fig,ax=canvas()
for name,label,color,marker in [('beta',r'$\beta$','#FF4500','o'),('alpha',r'$\alpha$','#708090','*')]:
    x,y=series(name)
    ax.plot(x,y,color=color,marker=marker,linewidth=1.6,markersize=7 if marker=='o' else 10,label=label)
ax.set_xlabel('Parameter')
ax.set_xlim(-0.02,1.02)
ax.set_xticks([i/10 for i in range(11)])
ax.legend(loc='lower center',ncol=2,framealpha=1)
save(fig,'sensitivity')

fig,ax=canvas()
x,y=series('L_equals_k')
assert x == list(range(4,21,2))
ax.plot(x,y,color='#FF4500',marker='o',linewidth=1.6,markersize=8)
ax.set_xlabel(r'$L$')
ax.set_xticks(x)
ax.set_xlim(3,21)
save(fig,'sensitivity_L')
print('Saved two vector PDF figures to',OUT)
