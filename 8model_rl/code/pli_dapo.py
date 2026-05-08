"""
Agent 7: PLI-DAPO — PLI augmented state + Group-Relative PPO
HPC path: /home/rahuldixit/aksh/rl_project/8model_rl/code/pli_dapo.py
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
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from scipy.io import loadmat
from tqdm import tqdm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

BASE_DIR    = Path("/home/rahuldixit/aksh/rl_project/8model_rl")
DATASET_DIR = Path("/home/rahuldixit/aksh/rl_project/eeg_feature_smooth")
AGENT_NAME  = "pli_dapo"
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

N_EMOTIONS=4; N_CHANNELS=62; N_BANDS=5
FEAT_DIM=N_CHANNELS*N_BANDS; N_TRIALS=24
PLV_DIM=64; PLI_DIM=64; CONN_DIM=PLV_DIM+PLI_DIM; AUG_DIM=FEAT_DIM+CONN_DIM
TRIAL_LABELS = {
    1: [1,2,3,0,2,0,0,1,0,1,2,1,1,1,2,3,2,2,3,3,0,3,0,3],
    2: [2,1,3,0,0,2,0,2,3,3,2,3,2,0,1,1,2,1,0,3,0,1,3,1],
    3: [1,2,2,1,3,3,3,1,1,0,0,2,3,0,2,0,2,3,0,0,2,0,1,0],
}
ACTOR_LR=3e-3; CRITIC_LR=1e-2; GAMMA=0.98; GAE_LAMBDA=0.95
CLIP_EPS=0.2; SELECT_FRAC=0.4; BETA_REG=0.01; ENT_COEF=0.05
N_UPDATES=4; BATCH_SIZE=512; N_EPOCHS=300
DAPO_G=8   # G=8 for practical HPC runtime

_logf = open(LOG_DIR / f"{AGENT_NAME}.log", "w", buffering=1)
def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True); _logf.write(line + "\n")

def load_one_mat(mat_path, session_id):
    mat=loadmat(str(mat_path)); labs=TRIAL_LABELS[session_id]
    all_f,all_l=[],[]
    for ti in range(N_TRIALS):
        key=f"de_LDS{ti+1}"
        if key not in mat:
            alt=[k for k in mat if not k.startswith("_")]
            key=alt[ti] if ti<len(alt) else None
        if key is None: continue
        arr=mat[key]
        if arr.ndim==3:   arr=arr.transpose(1,0,2).reshape(-1,FEAT_DIM).astype(np.float32)
        elif arr.ndim==2 and arr.shape[1]==FEAT_DIM: arr=arr.astype(np.float32)
        elif arr.ndim==2 and arr.shape[0]==FEAT_DIM: arr=arr.T.astype(np.float32)
        else: continue
        all_f.append(arr); all_l.append(np.full(len(arr),labs[ti],dtype=np.int64))
    return np.concatenate(all_f),np.concatenate(all_l)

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
    subjects_data=load_seediv(DATASET_DIR)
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

log("Computing supervised prototypes...")
mu_np=np.array([all_norm[all_labs==e].mean(0) for e in range(N_EMOTIONS)])
sig2_np=np.array([np.mean(np.sum((all_norm[all_labs==e]-mu_np[e])**2,axis=1)) for e in range(N_EMOTIONS)])
mu_t=torch.FloatTensor(mu_np).to(DEVICE); sig2_t=torch.FloatTensor(sig2_np).to(DEVICE)

def compute_plv_matrix(de_norm):
    T=de_norm.shape[0]; x=de_norm.reshape(T,N_BANDS,N_CHANNELS).transpose(0,2,1)
    norms=np.linalg.norm(x,axis=2,keepdims=True)+1e-8; xn=x/norms
    plv=np.abs(np.einsum("tif,tjf->tij",xn,xn)); np.einsum("tii->ti",plv)[:]=0.0
    return plv

def compute_pli_matrix(de_norm):
    T=de_norm.shape[0]; x=de_norm.reshape(T,N_BANDS,N_CHANNELS).transpose(0,2,1)
    real=x[:,:,[0,2,4]]; imag=x[:,:,[1,3]]
    rn=real/(np.linalg.norm(real,axis=2,keepdims=True)+1e-8)
    im=imag/(np.linalg.norm(imag,axis=2,keepdims=True)+1e-8)
    cr=np.einsum("tif,tjf->tij",rn,rn); ci=np.einsum("tif,tjf->tij",im,im)
    pli=np.clip(np.abs(ci)/(np.abs(cr)+1e-6),0.0,1.0)
    np.einsum("tii->ti",pli)[:]=0.0; return pli

def build_conn_pcas(subjects_norm_list):
    log("Building PLV/PLI PCAs...")
    triu=np.triu_indices(N_CHANNELS,k=1); plv_flat,pli_flat=[],[]
    for fn in subjects_norm_list:
        plv=compute_plv_matrix(fn); pli=compute_pli_matrix(fn)
        plv_flat.append(plv[:,triu[0],triu[1]]); pli_flat.append(pli[:,triu[0],triu[1]])
    plv_pca=PCA(n_components=PLV_DIM,random_state=SEED_VAL).fit(np.concatenate(plv_flat,0))
    pli_pca=PCA(n_components=PLI_DIM,random_state=SEED_VAL).fit(np.concatenate(pli_flat,0))
    return plv_pca,pli_pca

def augment_connectivity(de_norm,plv_pca,pli_pca):
    triu=np.triu_indices(N_CHANNELS,k=1)
    plv=compute_plv_matrix(de_norm); pli=compute_pli_matrix(de_norm)
    plv_emb=plv_pca.transform(plv[:,triu[0],triu[1]]).astype(np.float32)
    pli_emb=pli_pca.transform(pli[:,triu[0],triu[1]]).astype(np.float32)
    return np.concatenate([de_norm,plv_emb,pli_emb],axis=1)

subjects_norm=[subj_scalers[i].transform(subjects_data[i][0]).astype(np.float32)
               for i in range(len(subjects_data))]
PLV_PCA,PLI_PCA=build_conn_pcas(subjects_norm)

log("Computing connectivity prototypes...")
all_conn=np.concatenate([augment_connectivity(fn,PLV_PCA,PLI_PCA) for fn in subjects_norm],axis=0)
conn_mu_np=np.array([all_conn[all_labs==e].mean(0) for e in range(N_EMOTIONS)])
conn_sig2_np=np.array([np.mean(np.sum((all_conn[all_labs==e]-conn_mu_np[e])**2,axis=1)) for e in range(N_EMOTIONS)])
conn_mu_t=torch.FloatTensor(conn_mu_np).to(DEVICE); conn_sig2_t=torch.FloatTensor(conn_sig2_np).to(DEVICE)

def paper_reward(features,actions,mu_c,sig2_c,eps=1e-6):
    diff=features.unsqueeze(1)-mu_c.unsqueeze(0); dists=(diff**2).sum(-1)
    d_min,idx_min=dists.min(1); r_center=1.0/(1.0+d_min)
    if mu_c.shape[0]>1:
        intra=d_min; inv_var=1.0/(sig2_c+eps)
        w_dists=dists*inv_var.unsqueeze(0); w_sum=inv_var.unsqueeze(0).expand_as(dists).clone()
        mask=torch.zeros_like(dists); mask.scatter_(1,idx_min.unsqueeze(1),1.0)
        w_dists=w_dists*(1-mask); w_sum=w_sum*(1-mask)
        inter=(w_dists.sum(1)+eps)/(w_sum.sum(1)+eps); r_ii=torch.exp(-intra/(inter+eps))
    else: r_ii=torch.zeros_like(r_center)
    return (r_center+r_ii)*actions.float()

def connectivity_reward(aug_feats,actions,conn_mu,conn_sig2,eps=1e-6):
    cf=aug_feats[:,FEAT_DIM:]; cm=conn_mu[:,FEAT_DIM:]
    diff=cf.unsqueeze(1)-cm.unsqueeze(0); d=(diff**2).sum(-1).min(1)[0]
    return (1.0/(1.0+d))*actions.float()

def is_bad(t): return not torch.isfinite(t).all().item()
def top_k_mask(probs,frac=SELECT_FRAC):
    k=max(1,int(len(probs)*frac)); mask=np.zeros(len(probs),dtype=bool)
    mask[np.argsort(probs)[-k:]]=True; return mask

def dapo_adv(rews,vals,T,G):
    rg=rews.view(T,G)
    adv=((rg-rg.mean(1,keepdim=True))/(rg.std(1,keepdim=True)+1e-6)).reshape(-1).clamp(-5,5)
    ret=torch.zeros(T*G,device=DEVICE); g_=0.0
    for t in reversed(range(T*G)):
        nv=vals[t+1].item() if t<T*G-1 else 0.0
        g_=rews[t]+GAMMA*nv-vals[t]+GAMMA*GAE_LAMBDA*g_; ret[t]=g_+vals[t]
    return adv,ret

def save_ckpt(agent,label,epoch):
    ckpt={"epoch":epoch}
    for attr in ["actor","critic"]:
        obj=getattr(agent,attr,None)
        if obj is not None and hasattr(obj,"state_dict"): ckpt[attr]=obj.state_dict()
    torch.save(ckpt,CKPT_DIR/f"{label}_ep{epoch}.pt"); log(f"  Checkpoint ep{epoch}")

def mlp_net(in_d,out_d):
    return nn.Sequential(
        nn.Linear(in_d,512),nn.LayerNorm(512),nn.ReLU(),
        nn.Linear(512,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),
        nn.Linear(128,out_d)).to(DEVICE)

class PLIDAPOAgent:
    def __init__(self,mu_c,sig2_c,conn_mu,conn_sig2,G=DAPO_G):
        self.actor=mlp_net(AUG_DIM,2); self.critic=mlp_net(AUG_DIM,1)
        self.opt_a=torch.optim.Adam(self.actor.parameters(),lr=ACTOR_LR)
        self.opt_c=torch.optim.Adam(self.critic.parameters(),lr=CRITIC_LR)
        self.mu_c=mu_c; self.sig2_c=sig2_c; self.conn_mu=conn_mu; self.conn_sig2=conn_sig2
        self.lam=0.30; self.G=G; self.losses=[]

    def train_subject(self,fn_aug):
        feats=torch.FloatTensor(fn_aug).to(DEVICE); T=len(feats); G=self.G
        de=feats[:,:FEAT_DIM]
        fe=feats.unsqueeze(1).expand(-1,G,-1).reshape(-1,AUG_DIM)
        de_e=de.unsqueeze(1).expand(-1,G,-1).reshape(-1,FEAT_DIM)
        with torch.no_grad():
            with autocast(enabled=USE_AMP): lg=self.actor(fe); vals=self.critic(fe).squeeze(-1)
            d=Categorical(logits=lg); acts=d.sample(); olp=d.log_prob(acts)
            rp=paper_reward(de_e,acts,self.mu_c,self.sig2_c)
            rc=connectivity_reward(fe,acts,self.conn_mu,self.conn_sig2)
            rews=rp+self.lam*rc
            if is_bad(rews): return
        adv,ret=dapo_adv(rews,vals,T,G)
        for _ in range(N_UPDATES):
            for b in torch.randperm(T*G).split(BATCH_SIZE):
                if len(b)<4: continue
                with autocast(enabled=USE_AMP):
                    lg2=self.actor(fe[b]); d2=Categorical(logits=lg2)
                    ratio=(d2.log_prob(acts[b])-olp[b].detach()).exp()
                    l1=ratio*adv[b].detach(); l2=ratio.clamp(1-CLIP_EPS,1+CLIP_EPS)*adv[b].detach()
                    lp=-torch.min(l1,l2).mean()-ENT_COEF*d2.entropy().mean()
                    lp+=BETA_REG*(F.softmax(lg2,-1)[:,1].mean()-SELECT_FRAC)**2
                    lc=F.mse_loss(self.critic(fe[b]).squeeze(-1),ret[b].detach()); loss=lp+lc
                if is_bad(loss): continue
                amp_scaler.scale(loss).backward()
                amp_scaler.unscale_(self.opt_a); amp_scaler.unscale_(self.opt_c)
                nn.utils.clip_grad_norm_(list(self.actor.parameters()),0.5)
                nn.utils.clip_grad_norm_(list(self.critic.parameters()),0.5)
                amp_scaler.step(self.opt_a); amp_scaler.step(self.opt_c)
                amp_scaler.update(); self.opt_a.zero_grad(); self.opt_c.zero_grad()
                self.losses.append(loss.item())

    def select_segments(self,fn_aug,frac=SELECT_FRAC):
        f=torch.FloatTensor(fn_aug).to(DEVICE)
        with torch.no_grad():
            with autocast(enabled=USE_AMP): ps=F.softmax(self.actor(f),-1)[:,1].cpu().float().numpy()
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
            fn_aug=augment_connectivity(fn,PLV_PCA,PLI_PCA)
            mask=agent.select_segments(fn_aug)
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
    log("="*60); log(f"AGENT: {AGENT_NAME.upper()} (G={DAPO_G})"); log("="*60)
    agent=PLIDAPOAgent(mu_t,sig2_t,conn_mu_t,conn_sig2_t)
    epoch_losses=[]; t0=time.time(); consec_nan=0
    for epoch in tqdm(range(1,N_EPOCHS+1),desc=AGENT_NAME):
        indices=list(range(len(subjects_data))); random.shuffle(indices)
        for idx in indices:
            fr,_=subjects_data[idx]
            fn=subj_scalers[idx].transform(fr).astype(np.float32)
            fn_aug=augment_connectivity(fn,PLV_PCA,PLI_PCA)
            agent.train_subject(fn_aug)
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
