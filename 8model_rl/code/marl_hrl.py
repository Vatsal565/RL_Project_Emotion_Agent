"""
Agent 4: MARL-HRL — 5 band workers + manager (hierarchical RL)
HPC path: /home/rahuldixit/aksh/rl_project/8model_rl/code/marl_hrl.py
"""
import os, sys, time, json, random, warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.cuda.amp import GradScaler, autocast
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from scipy.io import loadmat
from tqdm import tqdm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

BASE_DIR    = Path("/home/rahuldixit/aksh/rl_project/8model_rl")
DATASET_DIR = Path("/home/rahuldixit/aksh/rl_project/eeg_feature_smooth")
AGENT_NAME  = "marl_hrl"
OUT_DIR     = BASE_DIR / "outputs" / AGENT_NAME
LOG_DIR     = OUT_DIR / "logs";    PLOT_DIR  = OUT_DIR / "plots"
RESULT_DIR  = OUT_DIR / "results"; CKPT_DIR  = OUT_DIR / "checkpoints"
for d in [LOG_DIR, PLOT_DIR, RESULT_DIR, CKPT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark        = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    print(f"GPU : {torch.cuda.get_device_name(0)}")
USE_AMP    = (DEVICE.type == "cuda")
amp_scaler = GradScaler(enabled=USE_AMP)
SEED_VAL   = 42
torch.manual_seed(SEED_VAL); np.random.seed(SEED_VAL); random.seed(SEED_VAL)
if DEVICE.type == "cuda": torch.cuda.manual_seed_all(SEED_VAL)

N_EMOTIONS = 4; N_CHANNELS = 62; N_BANDS = 5
FEAT_DIM = N_CHANNELS * N_BANDS; BAND_DIM = N_CHANNELS; N_TRIALS = 24
TRIAL_LABELS = {
    1: [1,2,3,0,2,0,0,1,0,1,2,1,1,1,2,3,2,2,3,3,0,3,0,3],
    2: [2,1,3,0,0,2,0,2,3,3,2,3,2,0,1,1,2,1,0,3,0,1,3,1],
    3: [1,2,2,1,3,3,3,1,1,0,0,2,3,0,2,0,2,3,0,0,2,0,1,0],
}
BAND_SLICES = {
    "delta": slice(0,62), "theta": slice(62,124),
    "alpha": slice(124,186), "beta": slice(186,248), "gamma": slice(248,310),
}
ACTOR_LR=3e-3; CRITIC_LR=1e-2; GAMMA=0.98; GAE_LAMBDA=0.95
CLIP_EPS=0.2; SELECT_FRAC=0.4; BETA_REG=0.01; ENT_COEF=0.05
N_UPDATES=4; BATCH_SIZE=512; N_EPOCHS=300; LSTM_HIDDEN=128

_logf = open(LOG_DIR / f"{AGENT_NAME}.log", "w", buffering=1)
def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True); _logf.write(line + "\n")

def load_one_mat(mat_path, session_id):
    mat = loadmat(str(mat_path)); labs = TRIAL_LABELS[session_id]
    all_f, all_l = [], []
    for ti in range(N_TRIALS):
        key = f"de_LDS{ti+1}"
        if key not in mat:
            alt = [k for k in mat if not k.startswith("_")]
            key = alt[ti] if ti < len(alt) else None
        if key is None: continue
        arr = mat[key]
        if arr.ndim==3:   arr=arr.transpose(1,0,2).reshape(-1,FEAT_DIM).astype(np.float32)
        elif arr.ndim==2 and arr.shape[1]==FEAT_DIM: arr=arr.astype(np.float32)
        elif arr.ndim==2 and arr.shape[0]==FEAT_DIM: arr=arr.T.astype(np.float32)
        else: continue
        all_f.append(arr); all_l.append(np.full(len(arr),labs[ti],dtype=np.int64))
    return np.concatenate(all_f), np.concatenate(all_l)

def load_seediv(feat_path):
    feat_path=Path(feat_path); subj_map={}
    for sid in [1,2,3]:
        for mp in sorted((feat_path/str(sid)).glob("*.mat")):
            s=int(mp.name.split("_")[0]); subj_map.setdefault(s,{})[sid]=mp
    data=[]
    for sid in sorted(subj_map):
        sf,sl=[],[]
        for s in sorted(subj_map[sid]):
            f,l=load_one_mat(subj_map[sid][s],s); sf.append(f); sl.append(l)
        feats=np.concatenate(sf); labels=np.concatenate(sl)
        log(f"  S{sid:02d} | wins={len(feats):4d} | dist={np.bincount(labels,minlength=4)}")
        data.append((feats,labels))
    return data

log("=== Loading SEED-IV ===")
if DATASET_DIR.is_dir():
    subjects_data = load_seediv(DATASET_DIR)
else:
    log("WARNING: Using synthetic data.")
    rng=np.random.RandomState(SEED_VAL); centres=rng.randn(N_EMOTIONS,FEAT_DIM)*2.0
    subjects_data=[]
    for s in range(15):
        shift=rng.randn(FEAT_DIM)*0.5; ff,ll=[],[]
        for e in range(N_EMOTIONS):
            ff.append(rng.randn(626,FEAT_DIM)*0.4+centres[e]+shift)
            ll.append(np.full(626,e,dtype=np.int64))
        F_=np.concatenate(ff).astype(np.float32); L_=np.concatenate(ll)
        idx=rng.permutation(len(F_)); subjects_data.append((F_[idx],L_[idx]))

all_raw=np.concatenate([s[0] for s in subjects_data])
all_labs=np.concatenate([s[1] for s in subjects_data])
global_scaler=StandardScaler().fit(all_raw)
all_norm=global_scaler.transform(all_raw).astype(np.float32)
subj_scalers=[StandardScaler().fit(fr) for fr,_ in subjects_data]

log("Computing supervised class-mean prototypes (global + per-band)...")
mu_np   = np.array([all_norm[all_labs==e].mean(0) for e in range(N_EMOTIONS)])
sig2_np = np.array([np.mean(np.sum((all_norm[all_labs==e]-mu_np[e])**2,axis=1))
                    for e in range(N_EMOTIONS)])
mu_t    = torch.FloatTensor(mu_np).to(DEVICE)
sig2_t  = torch.FloatTensor(sig2_np).to(DEVICE)

# Per-band prototypes for workers
mu_band = {}
for bname, bslice in BAND_SLICES.items():
    band_all=all_norm[:,bslice]
    bscl=StandardScaler().fit(band_all)
    bn=bscl.transform(band_all).astype(np.float32)
    bmu=np.array([bn[all_labs==e].mean(0) for e in range(N_EMOTIONS)])
    bs2=np.array([np.mean(np.sum((bn[all_labs==e]-bmu[e])**2,axis=1)) for e in range(N_EMOTIONS)])
    mu_band[bname]={"mu":torch.FloatTensor(bmu).to(DEVICE),"sig2":torch.FloatTensor(bs2).to(DEVICE),"scl":bscl}

def paper_reward(features, actions, mu_c, sig2_c, eps=1e-6):
    diff=features.unsqueeze(1)-mu_c.unsqueeze(0); dists=(diff**2).sum(-1)
    d_min,idx_min=dists.min(1); r_center=1.0/(1.0+d_min)
    if mu_c.shape[0]>1:
        intra=d_min; inv_var=1.0/(sig2_c+eps)
        w_dists=dists*inv_var.unsqueeze(0); w_sum=inv_var.unsqueeze(0).expand_as(dists).clone()
        mask=torch.zeros_like(dists); mask.scatter_(1,idx_min.unsqueeze(1),1.0)
        w_dists=w_dists*(1-mask); w_sum=w_sum*(1-mask)
        inter=(w_dists.sum(1)+eps)/(w_sum.sum(1)+eps)
        r_ii=torch.exp(-intra/(inter+eps))
    else: r_ii=torch.zeros_like(r_center)
    return (r_center+r_ii)*actions.float()

def is_bad(t): return not torch.isfinite(t).all().item()
def top_k_mask(probs,frac=SELECT_FRAC):
    k=max(1,int(len(probs)*frac)); mask=np.zeros(len(probs),dtype=bool)
    mask[np.argsort(probs)[-k:]]=True; return mask

def gae(rews,vals,T):
    adv=torch.zeros(T,device=DEVICE); ret=torch.zeros(T,device=DEVICE); g=0.0
    for t in reversed(range(T)):
        nv=vals[t+1].item() if t<T-1 else 0.0
        d=rews[t]+GAMMA*nv-vals[t]; g=d+GAMMA*GAE_LAMBDA*g
        adv[t]=g; ret[t]=g+vals[t]
    adv=(adv-adv.mean())/(adv.std()+1e-8); return adv,ret

def save_ckpt(agent, label, epoch):
    ckpt={"epoch":epoch,"type":type(agent).__name__}
    if hasattr(agent,"workers") and agent.workers is not None:
        ckpt["workers"]=[w.state_dict() for w in agent.workers]
    for attr in ["manager","manager_critic"]:
        obj=getattr(agent,attr,None)
        if obj is not None and hasattr(obj,"state_dict"): ckpt[attr]=obj.state_dict()
    torch.save(ckpt,CKPT_DIR/f"{label}_ep{epoch}.pt"); log(f"  Checkpoint ep{epoch}")

# ═══ NETWORKS ═══
class BandWorker(nn.Module):
    def __init__(self,hidden=64):
        super().__init__()
        self.lstm=nn.LSTM(BAND_DIM,hidden,batch_first=True)
        self.fc=nn.Sequential(nn.Linear(hidden,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,2))
    def forward(self,x):
        if x.dim()==2: x=x.unsqueeze(0)
        out,_=self.lstm(x); return self.fc(out).squeeze(0)

class ManagerActor(nn.Module):
    def __init__(self,hidden=128):
        super().__init__()
        self.lstm=nn.LSTM(FEAT_DIM+N_BANDS*2,hidden,batch_first=True)
        self.fc=nn.Sequential(nn.Linear(hidden,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,2))
    def forward(self,x_full,wlg):
        inp=torch.cat([x_full,wlg],-1)
        if inp.dim()==2: inp=inp.unsqueeze(0)
        out,_=self.lstm(inp); return self.fc(out).squeeze(0)

class ManagerCritic(nn.Module):
    def __init__(self,hidden=128):
        super().__init__()
        self.lstm=nn.LSTM(FEAT_DIM+N_BANDS*2,hidden,batch_first=True)
        self.fc=nn.Sequential(nn.Linear(hidden,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,1))
    def forward(self,x_full,wlg):
        inp=torch.cat([x_full,wlg],-1)
        if inp.dim()==2: inp=inp.unsqueeze(0)
        out,_=self.lstm(inp); return self.fc(out).squeeze(0).squeeze(-1)

class MARLHRLAgent:
    def __init__(self,mu_c,sig2_c):
        self.workers=nn.ModuleList([BandWorker() for _ in range(N_BANDS)]).to(DEVICE)
        self.w_critics=nn.ModuleList([
            nn.Sequential(nn.Linear(BAND_DIM,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1))
            for _ in range(N_BANDS)]).to(DEVICE)
        self.manager=ManagerActor().to(DEVICE)
        self.manager_critic=ManagerCritic().to(DEVICE)
        self.opt_w=[torch.optim.Adam(
            list(self.workers[i].parameters())+list(self.w_critics[i].parameters()),lr=ACTOR_LR)
            for i in range(N_BANDS)]
        self.opt_m=torch.optim.Adam(
            list(self.manager.parameters())+list(self.manager_critic.parameters()),lr=ACTOR_LR)
        self.mu_c=mu_c; self.sig2_c=sig2_c; self.losses=[]

    def train_subject(self,fn):
        feats=torch.FloatTensor(fn).to(DEVICE); T=len(feats); wlgs=[]
        for i,(bname,bslice) in enumerate(BAND_SLICES.items()):
            bf=feats[:,bslice]
            bmu=mu_band[bname]["mu"]; bsig2=mu_band[bname]["sig2"]
            with torch.no_grad():
                with autocast(enabled=USE_AMP): wlg=self.workers[i](bf)
                wd=Categorical(logits=wlg); wa=wd.sample(); wolp=wd.log_prob(wa)
                wval=self.w_critics[i](bf).squeeze(-1)
                bfn=(bf-bf.mean(0,keepdim=True))/(bf.std(0,keepdim=True)+1e-6)
                wrews=paper_reward(bfn,wa,bmu,bsig2)
                if is_bad(wrews): wlgs.append(wlg.detach()); continue
            wlgs.append(wlg.detach())
            wadv,wret=gae(wrews,wval,T)
            for _ in range(N_UPDATES):
                for b in torch.randperm(T).split(BATCH_SIZE):
                    if len(b)<4: continue
                    with autocast(enabled=USE_AMP): nlg=self.workers[i](bf[b])
                    nd=Categorical(logits=nlg)
                    ratio=(nd.log_prob(wa[b])-wolp[b].detach()).exp()
                    lp=-torch.min(ratio*wadv[b].detach(),ratio.clamp(1-CLIP_EPS,1+CLIP_EPS)*wadv[b].detach()).mean()
                    lp-=ENT_COEF*nd.entropy().mean()
                    lp+=BETA_REG*(F.softmax(nlg,-1)[:,1].mean()-SELECT_FRAC)**2
                    lc=F.mse_loss(self.w_critics[i](bf[b]).squeeze(-1),wret[b].detach())
                    loss=lp+lc
                    if is_bad(loss): continue
                    amp_scaler.scale(loss).backward()
                    amp_scaler.unscale_(self.opt_w[i])
                    nn.utils.clip_grad_norm_(self.workers[i].parameters(),0.5)
                    nn.utils.clip_grad_norm_(self.w_critics[i].parameters(),0.5)
                    amp_scaler.step(self.opt_w[i]); amp_scaler.update(); self.opt_w[i].zero_grad()

        all_wlg=torch.cat(wlgs,-1)
        with torch.no_grad():
            with autocast(enabled=USE_AMP): mlg=self.manager(feats,all_wlg)
            md=Categorical(logits=mlg); ma=md.sample(); molp=md.log_prob(ma)
            mval=self.manager_critic(feats,all_wlg)
            mrews=paper_reward(feats,ma,self.mu_c,self.sig2_c)
            wprobs=torch.stack([F.softmax(wlg,-1)[:,1] for wlg in wlgs],1)
            mrews=mrews+0.15*(wprobs*ma.float().unsqueeze(1)).mean(1)
            if is_bad(mrews): return
        madv,mret=gae(mrews,mval,T)
        for _ in range(N_UPDATES):
            for b in torch.randperm(T).split(BATCH_SIZE):
                if len(b)<4: continue
                with autocast(enabled=USE_AMP): nlg=self.manager(feats[b],all_wlg[b])
                nd=Categorical(logits=nlg)
                ratio=(nd.log_prob(ma[b])-molp[b].detach()).exp()
                lp=-torch.min(ratio*madv[b].detach(),ratio.clamp(1-CLIP_EPS,1+CLIP_EPS)*madv[b].detach()).mean()
                lp-=ENT_COEF*nd.entropy().mean()
                lp+=BETA_REG*(F.softmax(nlg,-1)[:,1].mean()-SELECT_FRAC)**2
                lc=F.mse_loss(self.manager_critic(feats[b],all_wlg[b]),mret[b].detach())
                loss=lp+lc
                if is_bad(loss): continue
                amp_scaler.scale(loss).backward()
                amp_scaler.unscale_(self.opt_m)
                nn.utils.clip_grad_norm_(self.manager.parameters(),0.5)
                nn.utils.clip_grad_norm_(self.manager_critic.parameters(),0.5)
                amp_scaler.step(self.opt_m); amp_scaler.update(); self.opt_m.zero_grad()
                self.losses.append(loss.item())

    def select_segments(self,fn,frac=SELECT_FRAC):
        feats=torch.FloatTensor(fn).to(DEVICE)
        with torch.no_grad():
            wlgs=[self.workers[i](feats[:,s]) for i,s in enumerate(BAND_SLICES.values())]
            all_wlg=torch.cat(wlgs,-1)
            mlg=self.manager(feats,all_wlg)
            ps=F.softmax(mlg,-1)[:,1].cpu().float().numpy()
        return top_k_mask(ps,frac)

class MLP(nn.Module):
    def __init__(self,in_dim=FEAT_DIM,n_cls=N_EMOTIONS,p=0.1):
        super().__init__()
        self.n=nn.Sequential(
            nn.Linear(in_dim,512),nn.BatchNorm1d(512),nn.ReLU(),nn.Dropout(p),
            nn.Linear(512,256),nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(p),
            nn.Linear(256,128),nn.BatchNorm1d(128),nn.ReLU(),nn.Dropout(p),
            nn.Linear(128,n_cls))
    def forward(self,x): return self.n(x)

def train_mlp(X,y,n_ep=50,lr=1e-3,bs=256,p=0.1,in_dim=FEAT_DIM):
    if len(X)<10 or len(np.unique(y))<2: return None
    m=MLP(in_dim,p=p).to(DEVICE)
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=1e-4)
    sc=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=n_ep,eta_min=1e-5)
    Xt=torch.FloatTensor(X).to(DEVICE); yt=torch.LongTensor(y).to(DEVICE); m.train()
    for _ in range(n_ep):
        idx=torch.randperm(len(Xt)); bats=idx.split(bs)
        if len(bats)>1 and len(bats[-1])==1: bats=bats[:-1]
        for b in bats:
            if len(b)<2: continue
            opt.zero_grad()
            with autocast(enabled=USE_AMP): loss=F.cross_entropy(m(Xt[b]),yt[b])
            amp_scaler.scale(loss).backward(); amp_scaler.step(opt); amp_scaler.update()
        sc.step()
    return m

def mlp_pred(model,X,mc=0):
    if model is None: return np.full(len(X),mc,dtype=int)
    model.eval()
    with torch.no_grad(): return model(torch.FloatTensor(X).to(DEVICE)).argmax(1).cpu().numpy()

def run_loocv(agent,label=AGENT_NAME):
    n=len(subjects_data); accs=[]; f1s=[]
    for ti in range(n):
        Xtr,ytr=[],[]
        for ri in range(n):
            if ri==ti: continue
            fr,lb=subjects_data[ri]
            ss=StandardScaler().fit(fr); fn=ss.transform(fr).astype(np.float32)
            mask=agent.select_segments(fn)
            if mask.sum()<10 or len(np.unique(lb[mask]))<2: mask=np.ones(len(fn),dtype=bool)
            Xtr.append(fn[mask]); ytr.append(lb[mask])
        Xtr=np.concatenate(Xtr); ytr=np.concatenate(ytr)
        fr_te,lb_te=subjects_data[ti]
        Xte=StandardScaler().fit(fr_te).transform(fr_te).astype(np.float32)
        mc=int(np.bincount(ytr).argmax())
        mlp=train_mlp(Xtr,ytr,in_dim=FEAT_DIM); preds=mlp_pred(mlp,Xte,mc)
        accs.append(accuracy_score(lb_te,preds))
        f1s.append(f1_score(lb_te,preds,average="weighted",zero_division=0))
    m=np.mean(accs)*100; s=np.std(accs)*100; f=np.mean(f1s)*100
    log(f"{label:<35} acc={m:.2f}±{s:.2f}%  f1={f:.2f}%")
    return np.array(accs),np.array(f1s)

def main():
    log("="*60); log(f"AGENT: {AGENT_NAME.upper()}"); log("="*60)
    agent=MARLHRLAgent(mu_t,sig2_t)
    epoch_losses=[]; t0=time.time(); consec_nan=0
    for epoch in tqdm(range(1,N_EPOCHS+1),desc=AGENT_NAME):
        indices=list(range(len(subjects_data))); random.shuffle(indices)
        for idx in indices:
            fr,_=subjects_data[idx]
            fn=subj_scalers[idx].transform(fr).astype(np.float32)
            agent.train_subject(fn)
        if agent.losses:
            recent=float(np.mean(agent.losses[-len(subjects_data)*2:]))
            if not np.isfinite(recent) or abs(recent)>1e4:
                consec_nan+=1
                if consec_nan>=3: log(f"EARLY STOP epoch {epoch}"); break
            else: consec_nan=0; epoch_losses.append(recent)
        if epoch%20==0:
            elapsed=time.time()-t0; eta=elapsed/epoch*(N_EPOCHS-epoch)
            lv=epoch_losses[-1] if epoch_losses else float("nan")
            log(f"  Ep {epoch:3d}/{N_EPOCHS} | loss={lv:.4f} | ETA={eta/60:.1f}min")
        if epoch%50==0: save_ckpt(agent,AGENT_NAME,epoch)
    log(f"Training done in {(time.time()-t0)/60:.1f} min")
    accs,f1s=run_loocv(agent,AGENT_NAME)
    result={"accs":accs.tolist(),"f1s":f1s.tolist(),
            "mean_acc":float(accs.mean()*100),"loss_history":epoch_losses}
    with open(RESULT_DIR/f"{AGENT_NAME}_results.json","w") as fh: json.dump(result,fh,indent=2)
    log(f"FINAL: acc={accs.mean()*100:.2f}±{accs.std()*100:.2f}%  vs paper: {accs.mean()*100-64.66:+.2f}%")

if __name__=="__main__":
    main()
