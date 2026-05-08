"""
Agent 2: SAC — Soft Actor-Critic (discrete actions)
All BUG-2 fixes: float32 only, Q-clamp, grad-clip, LayerNorm Q-nets
HPC path: /home/rahuldixit/aksh/rl_project/8model_rl/code/sac.py
"""
import os, sys, time, json, random, warnings, copy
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
AGENT_NAME  = "sac"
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
FEAT_DIM = N_CHANNELS * N_BANDS; N_TRIALS = 24
TRIAL_LABELS = {
    1: [1,2,3,0,2,0,0,1,0,1,2,1,1,1,2,3,2,2,3,3,0,3,0,3],
    2: [2,1,3,0,0,2,0,2,3,3,2,3,2,0,1,1,2,1,0,3,0,1,3,1],
    3: [1,2,2,1,3,3,3,1,1,0,0,2,3,0,2,0,2,3,0,0,2,0,1,0],
}
GAMMA=0.98; SELECT_FRAC=0.4; BATCH_SIZE=512; N_EPOCHS=300; LSTM_HIDDEN=128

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
        if arr.ndim == 3:
            arr = arr.transpose(1,0,2).reshape(-1,FEAT_DIM).astype(np.float32)
        elif arr.ndim == 2 and arr.shape[1] == FEAT_DIM: arr = arr.astype(np.float32)
        elif arr.ndim == 2 and arr.shape[0] == FEAT_DIM: arr = arr.T.astype(np.float32)
        else: continue
        all_f.append(arr); all_l.append(np.full(len(arr), labs[ti], dtype=np.int64))
    return np.concatenate(all_f), np.concatenate(all_l)

def load_seediv(feat_path):
    feat_path = Path(feat_path); subj_map = {}
    for sid in [1,2,3]:
        for mp in sorted((feat_path/str(sid)).glob("*.mat")):
            s = int(mp.name.split("_")[0]); subj_map.setdefault(s,{})[sid] = mp
    data = []
    for sid in sorted(subj_map):
        sf, sl = [], []
        for s in sorted(subj_map[sid]):
            f, l = load_one_mat(subj_map[sid][s], s); sf.append(f); sl.append(l)
        feats = np.concatenate(sf); labels = np.concatenate(sl)
        log(f"  S{sid:02d} | wins={len(feats):4d} | dist={np.bincount(labels,minlength=4)}")
        data.append((feats, labels))
    log(f"Loaded {len(data)} subjects"); return data

log("=== Loading SEED-IV ===")
if DATASET_DIR.is_dir():
    subjects_data = load_seediv(DATASET_DIR)
else:
    log("WARNING: Using synthetic data.")
    rng = np.random.RandomState(SEED_VAL); centres = rng.randn(N_EMOTIONS,FEAT_DIM)*2.0
    subjects_data = []
    for s in range(15):
        shift = rng.randn(FEAT_DIM)*0.5; ff, ll = [], []
        for e in range(N_EMOTIONS):
            ff.append(rng.randn(626,FEAT_DIM)*0.4+centres[e]+shift)
            ll.append(np.full(626,e,dtype=np.int64))
        F_ = np.concatenate(ff).astype(np.float32); L_ = np.concatenate(ll)
        idx = rng.permutation(len(F_)); subjects_data.append((F_[idx],L_[idx]))

all_raw = np.concatenate([s[0] for s in subjects_data])
all_labs= np.concatenate([s[1] for s in subjects_data])
global_scaler = StandardScaler().fit(all_raw)
all_norm      = global_scaler.transform(all_raw).astype(np.float32)
subj_scalers  = [StandardScaler().fit(fr) for fr,_ in subjects_data]

log("Computing supervised class-mean prototypes...")
mu_np   = np.array([all_norm[all_labs==e].mean(0) for e in range(N_EMOTIONS)])
sig2_np = np.array([np.mean(np.sum((all_norm[all_labs==e]-mu_np[e])**2,axis=1))
                    for e in range(N_EMOTIONS)])
mu_t    = torch.FloatTensor(mu_np).to(DEVICE)
sig2_t  = torch.FloatTensor(sig2_np).to(DEVICE)

def paper_reward(features, actions, mu_c, sig2_c, eps=1e-6):
    diff = features.unsqueeze(1) - mu_c.unsqueeze(0); dists = (diff**2).sum(-1)
    d_min, idx_min = dists.min(1); r_center = 1.0/(1.0+d_min)
    if mu_c.shape[0] > 1:
        intra=d_min; inv_var=1.0/(sig2_c+eps)
        w_dists=dists*inv_var.unsqueeze(0); w_sum=inv_var.unsqueeze(0).expand_as(dists).clone()
        mask=torch.zeros_like(dists); mask.scatter_(1,idx_min.unsqueeze(1),1.0)
        w_dists=w_dists*(1-mask); w_sum=w_sum*(1-mask)
        inter=(w_dists.sum(1)+eps)/(w_sum.sum(1)+eps)
        r_ii=torch.exp(-intra/(inter+eps))
    else: r_ii=torch.zeros_like(r_center)
    return (r_center+r_ii)*actions.float()

def is_bad(t): return not torch.isfinite(t).all().item()
def top_k_mask(probs, frac=SELECT_FRAC):
    k=max(1,int(len(probs)*frac)); mask=np.zeros(len(probs),dtype=bool)
    mask[np.argsort(probs)[-k:]]=True; return mask

def save_ckpt(agent, label, epoch):
    ckpt={"epoch":epoch,"type":type(agent).__name__}
    for attr in ["actor","q1","q2"]:
        obj=getattr(agent,attr,None)
        if obj is not None and hasattr(obj,"state_dict"): ckpt[attr]=obj.state_dict()
    torch.save(ckpt, CKPT_DIR/f"{label}_ep{epoch}.pt"); log(f"  Checkpoint saved ep{epoch}")

class LSTMActor(nn.Module):
    def __init__(self, feat_dim=FEAT_DIM, hidden=LSTM_HIDDEN):
        super().__init__()
        self.lstm=nn.LSTM(feat_dim,hidden,batch_first=True)
        self.fc=nn.Sequential(nn.Linear(hidden,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,2))
    def forward(self,x):
        if x.dim()==2: x=x.unsqueeze(0)
        out,_=self.lstm(x); return self.fc(out).squeeze(0)

class SACAgent:
    """All BUG-2 fixes: float32 only, Q-target clamped [-50,50], grad-clip, LayerNorm."""
    def __init__(self, mu_c, sig2_c):
        def qnet():
            return nn.Sequential(
                nn.Linear(FEAT_DIM,512), nn.LayerNorm(512), nn.ReLU(),
                nn.Linear(512,256), nn.ReLU(), nn.Linear(256,2)).to(DEVICE)
        self.actor = LSTMActor().to(DEVICE)
        self.q1    = qnet(); self.q2 = qnet()
        self.q1t   = copy.deepcopy(self.q1); self.q2t = copy.deepcopy(self.q2)
        self.log_a = torch.zeros(1,requires_grad=True,device=DEVICE)
        self.tgt_e = -np.log(0.5)*0.98
        self.opt_a = torch.optim.Adam(self.actor.parameters(),lr=3e-4)
        self.opt_q = torch.optim.Adam(list(self.q1.parameters())+list(self.q2.parameters()),lr=3e-4)
        self.opt_al= torch.optim.Adam([self.log_a],lr=3e-4)
        self.mu_c=mu_c; self.sig2_c=sig2_c; self.tau=0.005; self.losses=[]

    @property
    def alpha(self): return self.log_a.exp().clamp(1e-4,1.0)

    def _probs(self,x):
        logits=self.actor(x)
        return F.softmax(logits,-1),F.log_softmax(logits,-1)

    def _soft_update(self):
        for p,pt in zip(self.q1.parameters(),self.q1t.parameters()):
            pt.data.mul_(1-self.tau).add_(p.data,alpha=self.tau)
        for p,pt in zip(self.q2.parameters(),self.q2t.parameters()):
            pt.data.mul_(1-self.tau).add_(p.data,alpha=self.tau)

    def train_subject(self,fn):
        feats=torch.FloatTensor(fn).to(DEVICE); T=len(feats)
        fen=torch.cat([feats[1:],feats[-1:]],0)
        with torch.no_grad():
            p,_=self._probs(feats); acts=Categorical(probs=p).sample()
            rews=paper_reward(feats,acts,self.mu_c,self.sig2_c)
            if is_bad(rews): return
        for b in torch.randperm(T-1).split(BATCH_SIZE):
            b=b[b<T-1]
            if len(b)<4: continue
            s=feats[b]; a=acts[b]; r=rews[b]; sn=fen[b]
            with torch.no_grad():
                pn,lpn=self._probs(sn)
                qn=torch.min(self.q1t(sn),self.q2t(sn))
                vn=(pn*(qn-self.alpha*lpn)).sum(-1)
                tgt=(r+GAMMA*vn).clamp(-50.,50.)
            q1p=self.q1(s).gather(1,a.unsqueeze(1)).squeeze(1)
            q2p=self.q2(s).gather(1,a.unsqueeze(1)).squeeze(1)
            ql=F.mse_loss(q1p,tgt)+F.mse_loss(q2p,tgt)
            if is_bad(ql): continue
            self.opt_q.zero_grad(); ql.backward()
            nn.utils.clip_grad_norm_(self.q1.parameters(),1.0)
            nn.utils.clip_grad_norm_(self.q2.parameters(),1.0)
            self.opt_q.step()
            ps,lps=self._probs(s)
            with torch.no_grad(): qs=torch.min(self.q1(s),self.q2(s))
            al=-(ps*(qs-self.alpha*lps)).sum(-1).mean()
            if is_bad(al): continue
            self.opt_a.zero_grad(); al.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(),0.5)
            self.opt_a.step()
            ent=-(ps*lps).sum(-1).mean()
            alpl=self.log_a*(ent-self.tgt_e).detach()
            self.opt_al.zero_grad(); alpl.backward(); self.opt_al.step()
            self._soft_update(); self.losses.append((ql+al).item())

    def select_segments(self,fn,frac=SELECT_FRAC):
        f=torch.FloatTensor(fn).to(DEVICE)
        p,_=self._probs(f)
        return top_k_mask(p[:,1].detach().cpu().float().numpy(),frac)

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
    Xt=torch.FloatTensor(X).to(DEVICE); yt=torch.LongTensor(y).to(DEVICE)
    m.train()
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

def run_loocv(agent, label=AGENT_NAME):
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
        ss_te=StandardScaler().fit(fr_te); Xte=ss_te.transform(fr_te).astype(np.float32)
        mc=int(np.bincount(ytr).argmax())
        mlp=train_mlp(Xtr,ytr,in_dim=FEAT_DIM); preds=mlp_pred(mlp,Xte,mc)
        accs.append(accuracy_score(lb_te,preds))
        f1s.append(f1_score(lb_te,preds,average="weighted",zero_division=0))
    m=np.mean(accs)*100; s=np.std(accs)*100; f=np.mean(f1s)*100
    log(f"{label:<35} acc={m:.2f}±{s:.2f}%  f1={f:.2f}%")
    return np.array(accs),np.array(f1s)

def main():
    log("="*60); log(f"AGENT: {AGENT_NAME.upper()}"); log("="*60)
    agent=SACAgent(mu_t,sig2_t)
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
            else:
                consec_nan=0; epoch_losses.append(recent)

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
