"""Draw the simple pipeline diagram from the results CSV: python scripts/make_pipeline_diagram.py figures/pipeline_diagram.png"""
import sys, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
s=pd.read_csv("results/halflife/rq2_rq3_summary.csv"); s=s[s.classifier=="random_forest"].copy()
def acc(c,a): return f"{100*s[(s.condition==c)&(s.auditor==a)].acc_mean.iloc[0]:.1f}%"
aud=next(a for a in s.auditor.unique() if "phash" in a and "tau8" in a)
INK,MUT,OR,BL,GR="#17202a","#56616c","#d9480f","#1f6fc4","#1b7f3b"
plt.rcParams["font.family"]=["Segoe UI","DejaVu Sans"]
f=plt.figure(figsize=(16,9),dpi=120); ax=f.add_axes([0,0,1,1]); ax.set_xlim(0,160); ax.set_ylim(0,90); ax.axis("off")
def box(x,y,w,h,ec,fc="white"): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1.6",ec=ec,fc=fc,lw=2.2))
def t(x,y,s_,z,c=INK,b=False,ha="center"): ax.text(x,y,s_,fontsize=z,color=c,weight="bold" if b else "normal",ha=ha,va="center",linespacing=1.35)
def arr(a,b): ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="-|>",lw=2.4,color=MUT,mutation_scale=22,shrinkA=0,shrinkB=0))
t(8,83,"Image pipeline",30,b=True,ha="left")
top=[("1. Collect frames","6,000 frames\nfrom short videos"),("2. Make copies","Edited versions\nof each frame"),("3. Turn into numbers","Shape + colour\n2,020 numbers per image"),("4. Split by object","Train: 4 objects per type\nTest: 1 new object per type")]
W,G=31.5,6
for i,(a,b) in enumerate(top):
    x=8+i*(W+G); box(x,57,W,18,BL,"#eef5fc"); t(x+W/2,70.3,a,18,BL,True); t(x+W/2,62.8,b,15)
    if i<3: arr((x+W+.6,66),(x+W+G-.6,66))
t(80,46.5,"5. Train the same model three times and test on the same images",19,b=True)
ax.plot([136.25,136.25],[56.4,46.5],lw=2.4,color=MUT); arr((136.25,46.5),(122,46.5))
L=[("Clean training","No leaked images",acc("clean","none"),INK,"#f4f5f6"),
   ("Leaked training","Copies of test images added",acc("synthetic_easy","none"),OR,"#fdf0ea"),
   ("6. After the checker","Copies found and replaced",acc("synthetic_easy",aud),GR,"#ecf6ef")]
W2,G2=44,6
for i,(a,b,n,c,fc) in enumerate(L):
    x=8+i*(W2+G2); m=x+W2/2; box(x,12,W2,27,c,fc); t(m,34.5,a,19,c,True); t(m,29.3,b,15); t(m,19.5,n,38,c,True)
    if i==1: arr((x+W2+.6,25.5),(x+W2+G2-.6,25.5))
    arr((m,43.6),(m,39.6)) if i<2 else None
t(80,6,"Random forest accuracy, average of 10 runs. Leak shown: easy copies. Checker shown: pHash.",14,MUT)
print(aud,[l[2] for l in L]); f.savefig(sys.argv[1])
