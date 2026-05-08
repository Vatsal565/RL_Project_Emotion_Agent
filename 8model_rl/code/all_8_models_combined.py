"""
Emotion Agent — 8 RL Methods — HPC H100 (All Bugs Fixed)
=========================================================
BUG-1: save_checkpoint checks hasattr — no crash on SAC
BUG-2: SAC runs float32 only; grad-clip Q-nets; Q-target clamped [-50,50]
BUG-3: Supervised class-mean prototypes — K-Means removed entirely
BUG-4: NaN/inf guard + early-stop divergence detection in every agent
BUG-5: GATEncoder BatchNorm1d uses h1/h2=64 NOT N_CHANNELS=62
       (caused: RuntimeError: running_mean should contain 64 elements not 62)
"""
import os, sys, time, math, json, random, warnings, copy
from collections import deque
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

# ── PATHS ──────────────────────────────────────────────────────────────────────
BASE_DIR    = Path("/home/rahuldixit/aksh/rl_project/8model_rl")
DATASET_DIR = Path("/home/rahuldixit/aksh/rl_project/eeg_feature_smooth")
OUT_DIR     = BASE_DIR / "outputs" / "combined"
LOG_DIR     = OUT_DIR / "logs";    PLOT_DIR  = OUT_DIR / "plots"
RESULT_DIR  = OUT_DIR / "results"; CKPT_DIR  = OUT_DIR / "checkpoints"
for d in [LOG_DIR, PLOT_DIR, RESULT_DIR, CKPT_DIR]: d.mkdir(parents=True, exist_ok=True)

# ── DEVICE ─────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"GPU : {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory // 1024**2} MB")
USE_AMP = (DEVICE.type == "cuda")
amp_scaler = GradScaler(enabled=USE_AMP)
SEED_VAL = 42
torch.manual_seed(SEED_VAL); np.random.seed(SEED_VAL); random.seed(SEED_VAL)
if DEVICE.type == "cuda": torch.cuda.manual_seed_all(SEED_VAL)

# ── CONSTANTS ──────────────────────────────────────────────────────────────────
N_EMOTIONS = 4; N_CHANNELS = 62; N_BANDS = 5
FEAT_DIM = N_CHANNELS * N_BANDS  # 310
N_TRIALS = 24; BAND_DIM = N_CHANNELS
BAND_SLICES = {
    "delta": slice(0,62), "theta": slice(62,124),
    "alpha": slice(124,186), "beta": slice(186,248), "gamma": slice(248,310),
}
TRIAL_LABELS = {
    1: [1,2,3,0,2,0,0,1,0,1,2,1,1,1,2,3,2,2,3,3,0,3,0,3],
    2: [2,1,3,0,0,2,0,2,3,3,2,3,2,0,1,1,2,1,0,3,0,1,3,1],
    3: [1,2,2,1,3,3,3,1,1,0,0,2,3,0,2,0,2,3,0,0,2,0,1,0],
}
ACTOR_LR=3e-3; CRITIC_LR=1e-2; GAMMA=0.98; GAE_LAMBDA=0.95
CLIP_EPS=0.2; SELECT_FRAC=0.4; BETA_REG=0.01; ENT_COEF=0.05
N_UPDATES=4; BATCH_SIZE=512; N_EPOCHS=300; DAPO_G=8; LSTM_HIDDEN=128
PLV_DIM=64; PLI_DIM=64; CONN_DIM=PLV_DIM+PLI_DIM; AUG_DIM=FEAT_DIM+CONN_DIM
MEGA_DIM = FEAT_DIM + PLV_DIM + PLI_DIM + 64 + N_BANDS*2  # 512

# ── LOGGING ────────────────────────────────────────────────────────────────────
_logf = open(LOG_DIR / "training_8methods.log", "w", buffering=1)
def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True); _logf.write(line + "\n")

# ── DATA LOADING ───────────────────────────────────────────────────────────────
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
        if arr.ndim == 3: arr = arr.transpose(1,0,2).reshape(-1,FEAT_DIM).astype(np.float32)
        elif arr.ndim==2 and arr.shape[1]==FEAT_DIM: arr = arr.astype(np.float32)
        elif arr.ndim==2 and arr.shape[0]==FEAT_DIM: arr = arr.T.astype(np.float32)
        else: continue
        all_f.append(arr); all_l.append(np.full(len(arr),labs[ti],dtype=np.int64))
    return np.concatenate(all_f), np.concatenate(all_l)

def load_seediv(feat_path):
    feat_path = Path(feat_path); subj_map = {}
    for sid in [1,2,3]:
        for mp in sorted((feat_path/str(sid)).glob("*.mat")):
            s = int(mp.name.split("_")[0]); subj_map.setdefault(s,{})[sid] = mp
    data = []
    for sid in sorted(subj_map):
        sf,sl = [],[]
        for s in sorted(subj_map[sid]):
            f,l = load_one_mat(subj_map[sid][s],s); sf.append(f); sl.append(l)
        feats = np.concatenate(sf); labels = np.concatenate(sl)
        log(f"  S{sid:02d} | wins={len(feats):4d} | dist={np.bincount(labels,minlength=4)}")
        data.append((feats,labels))
    log(f"Loaded {len(data)} subjects"); return data

log(f"=== Loading SEED-IV ===")
if DATASET_DIR.is_dir():
    subjects_data = load_seediv(DATASET_DIR)
else:
    log("WARNING: Dataset not found. Using synthetic data.")
    rng = np.random.RandomState(SEED_VAL); centres = rng.randn(N_EMOTIONS,FEAT_DIM)*2.0
    subjects_data = []
    for s in range(15):
        shift = rng.randn(FEAT_DIM)*0.5; ff,ll = [],[]
        for e in range(N_EMOTIONS):
            ff.append(rng.randn(626,FEAT_DIM)*0.4+centres[e]+shift)
            ll.append(np.full(626,e,dtype=np.int64))
        F_ = np.concatenate(ff).astype(np.float32); L_ = np.concatenate(ll)
        idx = rng.permutation(len(F_)); subjects_data.append((F_[idx],L_[idx]))

all_raw = np.concatenate([s[0] for s in subjects_data])
all_labs = np.concatenate([s[1] for s in subjects_data])
global_scaler = StandardScaler().fit(all_raw)
all_norm = global_scaler.transform(all_raw).astype(np.float32)

# ── BUG-3: SUPERVISED PROTOTYPES ───────────────────────────────────────────────
log("Computing supervised class-mean prototypes (no K-Means)...")
mu_np = np.array([all_norm[all_labs==e].mean(0) for e in range(N_EMOTIONS)])
sigma2_np = np.array([np.mean(np.sum((all_norm[all_labs==e]-mu_np[e])**2,axis=1)) for e in range(N_EMOTIONS)])
mu_t = torch.FloatTensor(mu_np).to(DEVICE); sig2_t = torch.FloatTensor(sigma2_np).to(DEVICE)
log(f"Class sizes: {np.bincount(all_labs)}  sigma2: {sigma2_np.round(1)}")

mu_band = {}
for bname, bslice in BAND_SLICES.items():
    band_all = all_norm[:,bslice]; bscl = StandardScaler().fit(band_all)
    bn = bscl.transform(band_all).astype(np.float32)
    bmu = np.array([bn[all_labs==e].mean(0) for e in range(N_EMOTIONS)])
    bs2 = np.array([np.mean(np.sum((bn[all_labs==e]-bmu[e])**2,axis=1)) for e in range(N_EMOTIONS)])
    mu_band[bname] = {"mu":torch.FloatTensor(bmu).to(DEVICE),"sig2":torch.FloatTensor(bs2).to(DEVICE),"scl":bscl}

subj_scalers = [StandardScaler().fit(fr) for fr,_ in subjects_data]

# ── CONNECTIVITY ───────────────────────────────────────────────────────────────
def compute_plv_matrix(de_norm):
    T = de_norm.shape[0]; x = de_norm.reshape(T,N_BANDS,N_CHANNELS).transpose(0,2,1)
    norms = np.linalg.norm(x,axis=2,keepdims=True)+1e-8; xn = x/norms
    plv = np.abs(np.einsum("tif,tjf->tij",xn,xn)); np.einsum("tii->ti",plv)[:]=0.0; return plv

def compute_pli_matrix(de_norm):
    T = de_norm.shape[0]; x = de_norm.reshape(T,N_BANDS,N_CHANNELS).transpose(0,2,1)
    real = x[:,:,[0,2,4]]; imag = x[:,:,[1,3]]
    rn = real/(np.linalg.norm(real,axis=2,keepdims=True)+1e-8)
    im = imag/(np.linalg.norm(imag,axis=2,keepdims=True)+1e-8)
    cr = np.einsum("tif,tjf->tij",rn,rn); ci = np.einsum("tif,tjf->tij",im,im)
    pli = np.clip(np.abs(ci)/(np.abs(cr)+1e-6),0.0,1.0); np.einsum("tii->ti",pli)[:]=0.0; return pli

def build_conn_pcas(subjects_norm_list):
    log("Building PLV/PLI PCAs..."); triu = np.triu_indices(N_CHANNELS,k=1)
    plv_flat,pli_flat = [],[]
    for fn in subjects_norm_list:
        plv=compute_plv_matrix(fn); pli=compute_pli_matrix(fn)
        plv_flat.append(plv[:,triu[0],triu[1]]); pli_flat.append(pli[:,triu[0],triu[1]])
    plv_pca = PCA(n_components=PLV_DIM,random_state=SEED_VAL).fit(np.concatenate(plv_flat,0))
    pli_pca = PCA(n_components=PLI_DIM,random_state=SEED_VAL).fit(np.concatenate(pli_flat,0))
    log(f"  PLV var: {plv_pca.explained_variance_ratio_.sum()*100:.1f}%  PLI var: {pli_pca.explained_variance_ratio_.sum()*100:.1f}%")
    return plv_pca, pli_pca

def augment_connectivity(de_norm, plv_pca, pli_pca):
    triu = np.triu_indices(N_CHANNELS,k=1)
    plv=compute_plv_matrix(de_norm); pli=compute_pli_matrix(de_norm)
    plv_emb=plv_pca.transform(plv[:,triu[0],triu[1]]).astype(np.float32)
    pli_emb=pli_pca.transform(pli[:,triu[0],triu[1]]).astype(np.float32)
    return np.concatenate([de_norm,plv_emb,pli_emb],axis=1)

subjects_norm = [subj_scalers[i].transform(subjects_data[i][0]).astype(np.float32) for i in range(len(subjects_data))]
PLV_PCA, PLI_PCA = build_conn_pcas(subjects_norm)
log("Computing connectivity prototypes...")
all_conn = np.concatenate([augment_connectivity(fn,PLV_PCA,PLI_PCA) for fn in subjects_norm],axis=0)
conn_mu_np = np.array([all_conn[all_labs==e].mean(0) for e in range(N_EMOTIONS)])
conn_sig2_np = np.array([np.mean(np.sum((all_conn[all_labs==e]-conn_mu_np[e])**2,axis=1)) for e in range(N_EMOTIONS)])
conn_mu_t = torch.FloatTensor(conn_mu_np).to(DEVICE); conn_sig2_t = torch.FloatTensor(conn_sig2_np).to(DEVICE)

# ── ELECTRODE ADJACENCY ────────────────────────────────────────────────────────
def build_adjacency():
    pos_map = {
        "Fp1":(-0.18,0.92),"Fp2":(0.18,0.92),"F7":(-0.71,0.61),"F3":(-0.38,0.75),
        "Fz":(0,0.73),"F4":(0.38,0.75),"F8":(0.71,0.61),"FC5":(-0.59,0.40),
        "FC1":(-0.19,0.50),"FC2":(0.19,0.50),"FC6":(0.59,0.40),"T7":(-0.87,0),
        "C3":(-0.45,0),"Cz":(0,0),"C4":(0.45,0),"T8":(0.87,0),
        "FT9":(-0.98,0.22),"FT10":(0.98,0.22),"TP9":(-0.98,-0.22),"TP10":(0.98,-0.22),
        "CP5":(-0.59,-0.40),"CP1":(-0.19,-0.50),"CP2":(0.19,-0.50),"CP6":(0.59,-0.40),
        "P7":(-0.71,-0.61),"P3":(-0.38,-0.75),"Pz":(0,-0.73),"P4":(0.38,-0.75),
        "P8":(0.71,-0.61),"PO3":(-0.26,-0.87),"PO4":(0.26,-0.87),"O1":(-0.18,-0.92),
        "Oz":(0,-0.95),"O2":(0.18,-0.92),"AF3":(-0.19,0.82),"AF4":(0.19,0.82),
        "F1":(-0.19,0.78),"F2":(0.19,0.78),"F5":(-0.55,0.68),"F6":(0.55,0.68),
        "FC3":(-0.38,0.52),"FC4":(0.38,0.52),"C1":(-0.22,0),"C2":(0.22,0),
        "C5":(-0.67,0),"C6":(0.67,0),"CP3":(-0.38,-0.52),"CP4":(0.38,-0.52),
        "P1":(-0.19,-0.78),"P2":(0.19,-0.78),"P5":(-0.55,-0.68),"P6":(0.55,-0.68),
        "PO7":(-0.53,-0.82),"PO8":(0.53,-0.82),"PO9":(-0.71,-0.87),"PO10":(0.71,-0.87),
        "CB1":(-0.35,-0.97),"CB2":(0.35,-0.97),"FT7":(-0.83,0.32),"FT8":(0.83,0.32),
        "TP7":(-0.83,-0.32),"TP8":(0.83,-0.32),
    }
    keys = list(pos_map.keys())[:N_CHANNELS]
    while len(keys)<N_CHANNELS: keys.append(f"E{len(keys)}"); pos_map[keys[-1]]=(0.,0.)
    pos = np.array([pos_map[k] for k in keys])
    dist = np.linalg.norm(pos[:,None]-pos[None,:],axis=2)
    A = (dist<0.35).astype(np.float32); np.fill_diagonal(A,0.)
    deg = A.sum(1,keepdims=True).clip(min=1.); dinv = 1./np.sqrt(deg)
    return torch.FloatTensor(dinv*A*dinv.T).to(DEVICE)

ADJ = build_adjacency()
log(f"Electrode adjacency: {(ADJ>0).sum().item()} edges")

# ── REWARDS ────────────────────────────────────────────────────────────────────
def paper_reward(features, actions, mu_c, sig2_c, eps=1e-6):
    diff = features.unsqueeze(1)-mu_c.unsqueeze(0); dists = (diff**2).sum(-1)
    d_min,idx_min = dists.min(1); r_center = 1.0/(1.0+d_min)
    if mu_c.shape[0]>1:
        intra=d_min; inv_var=1.0/(sig2_c+eps)
        w_dists=dists*inv_var.unsqueeze(0); w_sum=inv_var.unsqueeze(0).expand_as(dists).clone()
        mask=torch.zeros_like(dists); mask.scatter_(1,idx_min.unsqueeze(1),1.0)
        w_dists=w_dists*(1-mask); w_sum=w_sum*(1-mask)
        inter=(w_dists.sum(1)+eps)/(w_sum.sum(1)+eps); r_ii=torch.exp(-intra/(inter+eps))
    else: r_ii=torch.zeros_like(r_center)
    return (r_center+r_ii)*actions.float()

def connectivity_reward(aug_feats, actions, conn_mu, conn_sig2, eps=1e-6):
    cf=aug_feats[:,FEAT_DIM:]; cm=conn_mu[:,FEAT_DIM:]
    diff=cf.unsqueeze(1)-cm.unsqueeze(0); d=(diff**2).sum(-1).min(1)[0]
    return (1.0/(1.0+d))*actions.float()

def is_bad(t): return not torch.isfinite(t).all().item()
def top_k_mask(probs, frac=SELECT_FRAC):
    k=max(1,int(len(probs)*frac)); mask=np.zeros(len(probs),dtype=bool)
    mask[np.argsort(probs)[-k:]]=True; return mask

# ── NETWORKS ───────────────────────────────────────────────────────────────────
class LSTMActor(nn.Module):
    def __init__(self,feat_dim=FEAT_DIM,hidden=LSTM_HIDDEN):
        super().__init__()
        self.lstm=nn.LSTM(feat_dim,hidden,batch_first=True)
        self.fc=nn.Sequential(nn.Linear(hidden,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,2))
    def forward(self,x):
        if x.dim()==2: x=x.unsqueeze(0)
        out,_=self.lstm(x); return self.fc(out).squeeze(0)

class LSTMCritic(nn.Module):
    def __init__(self,feat_dim=FEAT_DIM,hidden=LSTM_HIDDEN):
        super().__init__()
        self.lstm=nn.LSTM(feat_dim,hidden,batch_first=True)
        self.fc=nn.Sequential(nn.Linear(hidden,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,1))
    def forward(self,x):
        if x.dim()==2: x=x.unsqueeze(0)
        out,_=self.lstm(x); return self.fc(out).squeeze(0).squeeze(-1)

class GATLayer(nn.Module):
    def __init__(self,in_dim,out_dim,n_heads=4,dropout=0.1):
        super().__init__()
        assert out_dim%n_heads==0
        self.n_heads=n_heads; self.d_head=out_dim//n_heads
        self.W=nn.Linear(in_dim,out_dim,bias=False)
        self.a_src=nn.Parameter(torch.randn(1,n_heads,self.d_head))
        self.a_dst=nn.Parameter(torch.randn(1,n_heads,self.d_head))
        self.drop=nn.Dropout(dropout); self.leaky=nn.LeakyReLU(0.2)
        nn.init.xavier_uniform_(self.W.weight)
    def forward(self,x,A):
        T,N,_=x.shape; h=self.W(x).view(T,N,self.n_heads,self.d_head)
        e=self.leaky(h.unsqueeze(2)*self.a_src+h.unsqueeze(1)*self.a_dst).sum(-1)
        e=e.masked_fill(~(A>0).unsqueeze(0).unsqueeze(-1),-1e9)
        alpha=self.drop(F.softmax(e,dim=2)); h_t=h.permute(0,2,1,3)
        out=torch.matmul(alpha.permute(0,3,1,2),h_t).permute(0,2,1,3)
        return F.elu(out.reshape(T,N,-1))

class GATEncoder(nn.Module):
    """
    BUG-5 FIX: BatchNorm1d uses h1/h2=64, NOT N_CHANNELS=62.
    Previous buggy code:  self.bn1 = nn.BatchNorm1d(N_CHANNELS)  ← WRONG
    Fixed code:           self.bn1 = nn.BatchNorm1d(h1)           ← CORRECT
    """
    def __init__(self,in_dim=N_BANDS,h1=64,h2=64):
        super().__init__()
        self.gat1=GATLayer(in_dim,h1,n_heads=4); self.gat2=GATLayer(h1,h2,n_heads=4)
        self.bn1=nn.BatchNorm1d(h1)   # ✅ FIXED: h1=64, NOT N_CHANNELS=62
        self.bn2=nn.BatchNorm1d(h2)   # ✅ FIXED: h2=64, NOT N_CHANNELS=62
    def forward(self,x_flat,A=None):
        if A is None: A=ADJ
        T=x_flat.shape[0]; x=x_flat.view(T,N_BANDS,N_CHANNELS).permute(0,2,1)
        h=self.gat1(x,A)
        h=self.bn1(h.reshape(T*N_CHANNELS,-1)).view(T,N_CHANNELS,-1)
        h=self.gat2(h,A)
        h=self.bn2(h.reshape(T*N_CHANNELS,-1)).view(T,N_CHANNELS,-1)
        return h.mean(1)

# ── AUXILIARY ──────────────────────────────────────────────────────────────────
class ICM(nn.Module):
    def __init__(self,feat_dim=FEAT_DIM,phi=128):
        super().__init__()
        self.phi=nn.Sequential(nn.Linear(feat_dim,256),nn.ELU(),nn.Linear(256,phi))
        self.fwd=nn.Sequential(nn.Linear(phi+2,256),nn.ReLU(),nn.Linear(256,phi))
        self.inv=nn.Sequential(nn.Linear(phi*2,128),nn.ReLU(),nn.Linear(128,2))
    def intrinsic_reward(self,s,a,sn):
        ps,psn=self.phi(s),self.phi(sn)
        p=self.fwd(torch.cat([ps,F.one_hot(a,2).float()],-1))
        e=((p-psn.detach())**2).sum(-1); return e/(e.max()+1e-6)
    def loss(self,s,a,sn):
        ps,psn=self.phi(s),self.phi(sn)
        fl=F.mse_loss(self.fwd(torch.cat([ps,F.one_hot(a,2).float()],-1)),psn.detach())
        il=F.cross_entropy(self.inv(torch.cat([ps,psn.detach()],-1)),a)
        return 0.5*fl+0.5*il

class ContrastiveModule(nn.Module):
    def __init__(self,feat_dim=FEAT_DIM,proj=128):
        super().__init__()
        self.p=nn.Sequential(nn.Linear(feat_dim,256),nn.ReLU(),nn.Linear(256,proj))
    @staticmethod
    def aug(x,n=0.05,d=0.1): return x*(torch.rand_like(x)>d).float()+torch.randn_like(x)*n
    def loss(self,x,t=0.5):
        B=x.shape[0]
        if B<2: return torch.tensor(0.,device=x.device)
        z=torch.cat([F.normalize(self.p(self.aug(x)),1),F.normalize(self.p(self.aug(x)),1)])
        s=(z@z.T)/t; s=s.masked_fill(torch.eye(2*B,dtype=torch.bool,device=z.device),-1e9)
        return F.cross_entropy(s,torch.cat([torch.arange(B,2*B),torch.arange(B)]).to(z.device))
    def reward(self,x):
        with torch.no_grad():
            v1=F.normalize(self.p(self.aug(x)),1); v2=F.normalize(self.p(self.aug(x)),1)
            return ((v1*v2).sum(1)+1)/2

class RLHFModel(nn.Module):
    def __init__(self,feat_dim=FEAT_DIM):
        super().__init__()
        self.n=nn.Sequential(nn.Linear(feat_dim,256),nn.LayerNorm(256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,1))
    def forward(self,x): return self.n(x).squeeze(-1)
    def ploss(self,xw,xl): return -F.logsigmoid(self.forward(xw)-self.forward(xl)).mean()

def pretrain_rlhf(model,feats,mu_c,n=500):
    log("Pre-training RLHF..."); opt=torch.optim.Adam(model.parameters(),lr=3e-4); mu=mu_c.detach().cpu().numpy()
    for step in range(n):
        ia=np.random.randint(0,len(feats),512); ib=np.random.randint(0,len(feats),512)
        da=np.min(np.sum((feats[ia,None]-mu[None])**2,-1),-1); db=np.min(np.sum((feats[ib,None]-mu[None])**2,-1),-1)
        sw=da>db; ia[sw],ib[sw]=ib[sw].copy(),ia[sw].copy()
        loss=model.ploss(torch.FloatTensor(feats[ia]).to(DEVICE),torch.FloatTensor(feats[ib]).to(DEVICE))
        opt.zero_grad(); loss.backward(); opt.step()
        if (step+1)%100==0: log(f"  RLHF {step+1}/{n} loss={loss.item():.4f}")
    return model

class HERBuffer:
    def __init__(self,cap=100000): self.buf=deque(maxlen=cap)
    def push(self,s,a,r,sn,mu_c,sig2_c):
        self.buf.append((s,a,r,sn))
        if a==0:
            st=torch.FloatTensor(s).unsqueeze(0).to(DEVICE)
            rh=paper_reward(st,torch.ones(1,dtype=torch.long).to(DEVICE),mu_c,sig2_c).item()
            if rh<0.3: self.buf.append((s,0,1.0-rh,sn))
    def sample(self,n):
        if len(self.buf)<n: return None
        b=random.sample(list(self.buf),n)
        return (torch.FloatTensor(np.array([t[i] for t in b])) for i in range(4))
    def __len__(self): return len(self.buf)

class MLP(nn.Module):
    def __init__(self,in_dim=FEAT_DIM,n_cls=N_EMOTIONS,p=0.1):
        super().__init__()
        self.n=nn.Sequential(
            nn.Linear(in_dim,512),nn.BatchNorm1d(512),nn.ReLU(),nn.Dropout(p),
            nn.Linear(512,256),nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(p),
            nn.Linear(256,128),nn.BatchNorm1d(128),nn.ReLU(),nn.Dropout(p),nn.Linear(128,n_cls))
    def forward(self,x): return self.n(x)

def train_mlp(X,y,n_ep=200,lr=1e-3,bs=256,p=0.1,in_dim=FEAT_DIM):
    if len(X)<10 or len(np.unique(y))<2: return None
    m=MLP(in_dim,p=p).to(DEVICE); opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=1e-4)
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

# ── BUG-1: CHECKPOINT ──────────────────────────────────────────────────────────
def save_ckpt(agent,label,epoch):
    ckpt={"epoch":epoch,"type":type(agent).__name__}
    for attr in ["actor","critic","q1","q2","enc","manager","manager_critic"]:
        obj=getattr(agent,attr,None)
        if obj is not None and hasattr(obj,"state_dict"): ckpt[attr]=obj.state_dict()
    if hasattr(agent,"workers") and agent.workers is not None:
        ckpt["workers"]=[w.state_dict() for w in agent.workers]
    path=CKPT_DIR/f"{label.replace(' ','_')}_ep{epoch}.pt"
    torch.save(ckpt,path); log(f"  Checkpoint: {path}")

# ── GAE / DAPO / PPO ───────────────────────────────────────────────────────────
def gae(rews,vals,T):
    adv=torch.zeros(T,device=DEVICE); ret=torch.zeros(T,device=DEVICE); g=0.0
    for t in reversed(range(T)):
        nv=vals[t+1].item() if t<T-1 else 0.0; d=rews[t]+GAMMA*nv-vals[t]
        g=d+GAMMA*GAE_LAMBDA*g; adv[t]=g; ret[t]=g+vals[t]
    adv=(adv-adv.mean())/(adv.std()+1e-8); return adv,ret

def dapo_adv(rews,vals,T,G):
    rg=rews.view(T,G)
    adv=((rg-rg.mean(1,keepdim=True))/(rg.std(1,keepdim=True)+1e-6)).reshape(-1).clamp(-5,5)
    ret=torch.zeros(T*G,device=DEVICE); g_=0.0
    for t in reversed(range(T*G)):
        nv=vals[t+1].item() if t<T*G-1 else 0.0
        g_=rews[t]+GAMMA*nv-vals[t]+GAMMA*GAE_LAMBDA*g_; ret[t]=g_+vals[t]
    return adv,ret

def ppo_step(actor_fn,critic_fn,opt_a,opt_c,feats,acts,olp,adv,ret):
    total=0.0
    for _ in range(N_UPDATES):
        for b in torch.randperm(len(feats)).split(BATCH_SIZE):
            if len(b)<4: continue
            with autocast(enabled=USE_AMP):
                lg2=actor_fn(feats[b]); d2=Categorical(logits=lg2)
                ratio=(d2.log_prob(acts[b])-olp[b].detach()).exp()
                l1=ratio*adv[b].detach(); l2=ratio.clamp(1-CLIP_EPS,1+CLIP_EPS)*adv[b].detach()
                lp=-torch.min(l1,l2).mean()-ENT_COEF*d2.entropy().mean()
                lp+=BETA_REG*(F.softmax(lg2,-1)[:,1].mean()-SELECT_FRAC)**2
                lc=F.mse_loss(critic_fn(feats[b]),ret[b].detach()); loss=lp+lc
            if is_bad(loss): continue
            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(opt_a); amp_scaler.unscale_(opt_c)
            nn.utils.clip_grad_norm_(list(opt_a.param_groups[0]["params"]),0.5)
            nn.utils.clip_grad_norm_(list(opt_c.param_groups[0]["params"]),0.5)
            amp_scaler.step(opt_a); amp_scaler.step(opt_c); amp_scaler.update()
            opt_a.zero_grad(); opt_c.zero_grad(); total+=loss.item()
    return total

# ── AGENT 1: PPO-Paper ─────────────────────────────────────────────────────────
class PPOPaperAgent:
    def __init__(self,mu_c,sig2_c):
        self.actor=LSTMActor().to(DEVICE); self.critic=LSTMCritic().to(DEVICE)
        self.opt_a=torch.optim.Adam(self.actor.parameters(),lr=ACTOR_LR)
        self.opt_c=torch.optim.Adam(self.critic.parameters(),lr=CRITIC_LR)
        self.mu_c=mu_c; self.sig2_c=sig2_c; self.losses=[]
    def train_subject(self,fn):
        feats=torch.FloatTensor(fn).to(DEVICE); T=len(feats)
        with torch.no_grad():
            with autocast(enabled=USE_AMP): logits=self.actor(feats)
            d=Categorical(logits=logits); acts=d.sample(); olp=d.log_prob(acts)
            with autocast(enabled=USE_AMP): vals=self.critic(feats)
            rews=paper_reward(feats,acts,self.mu_c,self.sig2_c)
            if is_bad(rews): return
        adv,ret=gae(rews,vals,T)
        l=ppo_step(self.actor,self.critic,self.opt_a,self.opt_c,feats,acts,olp,adv,ret)
        self.losses.append(l)
    def select_segments(self,fn,frac=SELECT_FRAC):
        f=torch.FloatTensor(fn).to(DEVICE)
        with torch.no_grad():
            with autocast(enabled=USE_AMP): ps=F.softmax(self.actor(f),-1)[:,1].cpu().float().numpy()
        return top_k_mask(ps,frac)

# ── AGENT 2: SAC (BUG-2 FIXED) ─────────────────────────────────────────────────
class SACAgent:
    def __init__(self,mu_c,sig2_c):
        def qnet(): return nn.Sequential(nn.Linear(FEAT_DIM,512),nn.LayerNorm(512),nn.ReLU(),nn.Linear(512,256),nn.ReLU(),nn.Linear(256,2)).to(DEVICE)
        self.actor=LSTMActor().to(DEVICE); self.q1=qnet(); self.q2=qnet()
        self.q1t=copy.deepcopy(self.q1); self.q2t=copy.deepcopy(self.q2)
        self.log_a=torch.zeros(1,requires_grad=True,device=DEVICE); self.tgt_e=-np.log(0.5)*0.98
        self.opt_a=torch.optim.Adam(self.actor.parameters(),lr=3e-4)
        self.opt_q=torch.optim.Adam(list(self.q1.parameters())+list(self.q2.parameters()),lr=3e-4)
        self.opt_al=torch.optim.Adam([self.log_a],lr=3e-4)
        self.mu_c=mu_c; self.sig2_c=sig2_c; self.tau=0.005; self.losses=[]
    @property
    def alpha(self): return self.log_a.exp().clamp(1e-4,1.0)
    def _probs(self,x): logits=self.actor(x); return F.softmax(logits,-1),F.log_softmax(logits,-1)
    def _soft_update(self):
        for p,pt in zip(self.q1.parameters(),self.q1t.parameters()): pt.data.mul_(1-self.tau).add_(p.data,alpha=self.tau)
        for p,pt in zip(self.q2.parameters(),self.q2t.parameters()): pt.data.mul_(1-self.tau).add_(p.data,alpha=self.tau)
    def train_subject(self,fn):
        feats=torch.FloatTensor(fn).to(DEVICE); T=len(feats); fen=torch.cat([feats[1:],feats[-1:]],0)
        with torch.no_grad():
            p,_=self._probs(feats); acts=Categorical(probs=p).sample()
            rews=paper_reward(feats,acts,self.mu_c,self.sig2_c)
            if is_bad(rews): return
        for b in torch.randperm(T-1).split(BATCH_SIZE):
            b=b[b<T-1]
            if len(b)<4: continue
            s=feats[b]; a=acts[b]; r=rews[b]; sn=fen[b]
            with torch.no_grad():
                pn,lpn=self._probs(sn); qn=torch.min(self.q1t(sn),self.q2t(sn))
                vn=(pn*(qn-self.alpha*lpn)).sum(-1); tgt=(r+GAMMA*vn).clamp(-50.,50.)
            q1p=self.q1(s).gather(1,a.unsqueeze(1)).squeeze(1); q2p=self.q2(s).gather(1,a.unsqueeze(1)).squeeze(1)
            ql=F.mse_loss(q1p,tgt)+F.mse_loss(q2p,tgt)
            if is_bad(ql): continue
            self.opt_q.zero_grad(); ql.backward()
            nn.utils.clip_grad_norm_(self.q1.parameters(),1.0); nn.utils.clip_grad_norm_(self.q2.parameters(),1.0)
            self.opt_q.step()
            ps,lps=self._probs(s)
            with torch.no_grad(): qs=torch.min(self.q1(s),self.q2(s))
            al=-(ps*(qs-self.alpha*lps)).sum(-1).mean()
            if is_bad(al): continue
            self.opt_a.zero_grad(); al.backward(); nn.utils.clip_grad_norm_(self.actor.parameters(),0.5); self.opt_a.step()
            ent=-(ps*lps).sum(-1).mean(); alpl=self.log_a*(ent-self.tgt_e).detach()
            self.opt_al.zero_grad(); alpl.backward(); self.opt_al.step()
            self._soft_update(); self.losses.append((ql+al).item())
    def select_segments(self,fn,frac=SELECT_FRAC):
        f=torch.FloatTensor(fn).to(DEVICE); p,_=self._probs(f)
        return top_k_mask(p[:,1].detach().cpu().float().numpy(),frac)

# ── AGENT 3: DAPO ──────────────────────────────────────────────────────────────
class DAPOAgent:
    def __init__(self,mu_c,sig2_c,G=DAPO_G):
        self.actor=LSTMActor().to(DEVICE); self.critic=LSTMCritic().to(DEVICE)
        self.opt_a=torch.optim.Adam(self.actor.parameters(),lr=ACTOR_LR)
        self.opt_c=torch.optim.Adam(self.critic.parameters(),lr=CRITIC_LR)
        self.mu_c=mu_c; self.sig2_c=sig2_c; self.G=G; self.losses=[]
    def train_subject(self,fn):
        feats=torch.FloatTensor(fn).to(DEVICE); T=len(feats); G=self.G
        fe=feats.unsqueeze(1).expand(-1,G,-1).reshape(-1,FEAT_DIM)
        with torch.no_grad():
            with autocast(enabled=USE_AMP): lg=self.actor(fe)
            d=Categorical(logits=lg); acts=d.sample(); olp=d.log_prob(acts)
            with autocast(enabled=USE_AMP): vals=self.critic(fe)
            rews=paper_reward(fe,acts,self.mu_c,self.sig2_c)
            if is_bad(rews): return
        adv,ret=dapo_adv(rews,vals,T,G)
        l=ppo_step(self.actor,self.critic,self.opt_a,self.opt_c,fe,acts,olp,adv,ret)
        self.losses.append(l)
    def select_segments(self,fn,frac=SELECT_FRAC):
        f=torch.FloatTensor(fn).to(DEVICE)
        with torch.no_grad():
            with autocast(enabled=USE_AMP): ps=F.softmax(self.actor(f),-1)[:,1].cpu().float().numpy()
        return top_k_mask(ps,frac)

# ── AGENT 4: MARL-HRL ──────────────────────────────────────────────────────────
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
        self.w_critics=nn.ModuleList([nn.Sequential(nn.Linear(BAND_DIM,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1)) for _ in range(N_BANDS)]).to(DEVICE)
        self.manager=ManagerActor().to(DEVICE); self.manager_critic=ManagerCritic().to(DEVICE)
        self.opt_w=[torch.optim.Adam(list(self.workers[i].parameters())+list(self.w_critics[i].parameters()),lr=ACTOR_LR) for i in range(N_BANDS)]
        self.opt_m=torch.optim.Adam(list(self.manager.parameters())+list(self.manager_critic.parameters()),lr=ACTOR_LR)
        self.mu_c=mu_c; self.sig2_c=sig2_c; self.losses=[]
    def train_subject(self,fn):
        feats=torch.FloatTensor(fn).to(DEVICE); T=len(feats); wlgs=[]
        for i,(bname,bslice) in enumerate(BAND_SLICES.items()):
            bf=feats[:,bslice]; bmu=mu_band[bname]["mu"]; bsig2=mu_band[bname]["sig2"]
            with torch.no_grad():
                with autocast(enabled=USE_AMP): wlg=self.workers[i](bf)
                wd=Categorical(logits=wlg); wa=wd.sample(); wolp=wd.log_prob(wa)
                wval=self.w_critics[i](bf).squeeze(-1)
                bfn=(bf-bf.mean(0,keepdim=True))/(bf.std(0,keepdim=True)+1e-6)
                wrews=paper_reward(bfn,wa,bmu,bsig2)
                if is_bad(wrews): wlgs.append(wlg.detach()); continue
            wlgs.append(wlg.detach()); wadv,wret=gae(wrews,wval,T)
            for _ in range(N_UPDATES):
                for b in torch.randperm(T).split(BATCH_SIZE):
                    if len(b)<4: continue
                    with autocast(enabled=USE_AMP): nlg=self.workers[i](bf[b])
                    nd=Categorical(logits=nlg); ratio=(nd.log_prob(wa[b])-wolp[b].detach()).exp()
                    lp=-torch.min(ratio*wadv[b].detach(),ratio.clamp(1-CLIP_EPS,1+CLIP_EPS)*wadv[b].detach()).mean()
                    lp-=ENT_COEF*nd.entropy().mean(); lp+=BETA_REG*(F.softmax(nlg,-1)[:,1].mean()-SELECT_FRAC)**2
                    lc=F.mse_loss(self.w_critics[i](bf[b]).squeeze(-1),wret[b].detach()); loss=lp+lc
                    if is_bad(loss): continue
                    amp_scaler.scale(loss).backward(); amp_scaler.unscale_(self.opt_w[i])
                    nn.utils.clip_grad_norm_(self.workers[i].parameters(),0.5); nn.utils.clip_grad_norm_(self.w_critics[i].parameters(),0.5)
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
                nd=Categorical(logits=nlg); ratio=(nd.log_prob(ma[b])-molp[b].detach()).exp()
                lp=-torch.min(ratio*madv[b].detach(),ratio.clamp(1-CLIP_EPS,1+CLIP_EPS)*madv[b].detach()).mean()
                lp-=ENT_COEF*nd.entropy().mean(); lp+=BETA_REG*(F.softmax(nlg,-1)[:,1].mean()-SELECT_FRAC)**2
                lc=F.mse_loss(self.manager_critic(feats[b],all_wlg[b]),mret[b].detach()); loss=lp+lc
                if is_bad(loss): continue
                amp_scaler.scale(loss).backward(); amp_scaler.unscale_(self.opt_m)
                nn.utils.clip_grad_norm_(self.manager.parameters(),0.5); nn.utils.clip_grad_norm_(self.manager_critic.parameters(),0.5)
                amp_scaler.step(self.opt_m); amp_scaler.update(); self.opt_m.zero_grad(); self.losses.append(loss.item())
    def select_segments(self,fn,frac=SELECT_FRAC):
        feats=torch.FloatTensor(fn).to(DEVICE)
        with torch.no_grad():
            wlgs=[self.workers[i](feats[:,s]) for i,s in enumerate(BAND_SLICES.values())]
            all_wlg=torch.cat(wlgs,-1); mlg=self.manager(feats,all_wlg)
            ps=F.softmax(mlg,-1)[:,1].cpu().float().numpy()
        return top_k_mask(ps,frac)

# ── AGENT 5: Graph-SAC (BUG-5 FIXED) ──────────────────────────────────────────
class GraphSACAgent:
    def __init__(self,mu_c,sig2_c):
        class GraphNet(nn.Module):
            def __init__(self,out):
                super().__init__()
                self.gat=GATEncoder()  # uses fixed GATEncoder
                self.fc=nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,out))
            def forward(self,x): return self.fc(self.gat(x))
        self.actor=GraphNet(2).to(DEVICE); self.q1=GraphNet(2).to(DEVICE); self.q2=GraphNet(2).to(DEVICE)
        self.q1t=copy.deepcopy(self.q1); self.q2t=copy.deepcopy(self.q2)
        self.log_a=torch.zeros(1,requires_grad=True,device=DEVICE); self.tgt_e=-np.log(0.5)*0.98
        self.opt_a=torch.optim.Adam(self.actor.parameters(),lr=3e-4)
        self.opt_q=torch.optim.Adam(list(self.q1.parameters())+list(self.q2.parameters()),lr=3e-4)
        self.opt_al=torch.optim.Adam([self.log_a],lr=3e-4)
        self.mu_c=mu_c; self.sig2_c=sig2_c; self.tau=0.005; self.losses=[]
    @property
    def alpha(self): return self.log_a.exp().clamp(1e-4,1.0)
    def _probs(self,x): logits=self.actor(x); return F.softmax(logits,-1),F.log_softmax(logits,-1)
    def _soft_update(self):
        for p,pt in zip(self.q1.parameters(),self.q1t.parameters()): pt.data.mul_(1-self.tau).add_(p.data,alpha=self.tau)
        for p,pt in zip(self.q2.parameters(),self.q2t.parameters()): pt.data.mul_(1-self.tau).add_(p.data,alpha=self.tau)
    def train_subject(self,fn):
        feats=torch.FloatTensor(fn).to(DEVICE); T=len(feats); fen=torch.cat([feats[1:],feats[-1:]],0)
        with torch.no_grad():
            p,_=self._probs(feats); acts=Categorical(probs=p).sample()
            rews=paper_reward(feats,acts,self.mu_c,self.sig2_c)
            if is_bad(rews): return
        for b in torch.randperm(T-1).split(BATCH_SIZE):
            b=b[b<T-1]
            if len(b)<4: continue
            s=feats[b]; a=acts[b]; r=rews[b]; sn=fen[b]
            with torch.no_grad():
                pn,lpn=self._probs(sn); qn=torch.min(self.q1t(sn),self.q2t(sn))
                vn=(pn*(qn-self.alpha*lpn)).sum(-1); tgt=(r+GAMMA*vn).clamp(-50.,50.)
            q1p=self.q1(s).gather(1,a.unsqueeze(1)).squeeze(1); q2p=self.q2(s).gather(1,a.unsqueeze(1)).squeeze(1)
            ql=F.mse_loss(q1p,tgt)+F.mse_loss(q2p,tgt)
            if is_bad(ql): continue
            self.opt_q.zero_grad(); ql.backward()
            nn.utils.clip_grad_norm_(self.q1.parameters(),1.0); nn.utils.clip_grad_norm_(self.q2.parameters(),1.0); self.opt_q.step()
            ps,lps=self._probs(s)
            with torch.no_grad(): qs=torch.min(self.q1(s),self.q2(s))
            al=-(ps*(qs-self.alpha*lps)).sum(-1).mean()
            if is_bad(al): continue
            self.opt_a.zero_grad(); al.backward(); nn.utils.clip_grad_norm_(self.actor.parameters(),0.5); self.opt_a.step()
            ent=-(ps*lps).sum(-1).mean(); alpl=self.log_a*(ent-self.tgt_e).detach()
            self.opt_al.zero_grad(); alpl.backward(); self.opt_al.step(); self._soft_update(); self.losses.append((ql+al).item())
    def select_segments(self,fn,frac=SELECT_FRAC):
        f=torch.FloatTensor(fn).to(DEVICE); p,_=self._probs(f)
        return top_k_mask(p[:,1].detach().cpu().float().numpy(),frac)

# ── SHARED MLP FACTORY ─────────────────────────────────────────────────────────
def mlp_net(in_d,out_d):
    return nn.Sequential(nn.Linear(in_d,512),nn.LayerNorm(512),nn.ReLU(),nn.Linear(512,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,out_d)).to(DEVICE)

# ── AGENT 6: PLV-PPO ───────────────────────────────────────────────────────────
class PLVPPOAgent:
    def __init__(self,mu_c,sig2_c,conn_mu,conn_sig2):
        self.actor=mlp_net(AUG_DIM,2); self.critic=mlp_net(AUG_DIM,1)
        self.opt_a=torch.optim.Adam(self.actor.parameters(),lr=ACTOR_LR)
        self.opt_c=torch.optim.Adam(self.critic.parameters(),lr=CRITIC_LR)
        self.mu_c=mu_c; self.sig2_c=sig2_c; self.conn_mu=conn_mu; self.conn_sig2=conn_sig2; self.lam=0.25; self.losses=[]
    def train_subject(self,fn_aug):
        feats=torch.FloatTensor(fn_aug).to(DEVICE); T=len(feats); de=feats[:,:FEAT_DIM]
        with torch.no_grad():
            with autocast(enabled=USE_AMP): lg=self.actor(feats); vals=self.critic(feats).squeeze(-1)
            d=Categorical(logits=lg); acts=d.sample(); olp=d.log_prob(acts)
            rp=paper_reward(de,acts,self.mu_c,self.sig2_c); rc=connectivity_reward(feats,acts,self.conn_mu,self.conn_sig2)
            rews=rp+self.lam*rc
            if is_bad(rews): return
        adv,ret=gae(rews,vals,T)
        for _ in range(N_UPDATES):
            for b in torch.randperm(T).split(BATCH_SIZE):
                if len(b)<4: continue
                with autocast(enabled=USE_AMP):
                    lg2=self.actor(feats[b]); d2=Categorical(logits=lg2)
                    ratio=(d2.log_prob(acts[b])-olp[b].detach()).exp()
                    l1=ratio*adv[b].detach(); l2=ratio.clamp(1-CLIP_EPS,1+CLIP_EPS)*adv[b].detach()
                    lp=-torch.min(l1,l2).mean()-ENT_COEF*d2.entropy().mean()
                    lp+=BETA_REG*(F.softmax(lg2,-1)[:,1].mean()-SELECT_FRAC)**2
                    lc=F.mse_loss(self.critic(feats[b]).squeeze(-1),ret[b].detach()); loss=lp+lc
                if is_bad(loss): continue
                amp_scaler.scale(loss).backward(); amp_scaler.unscale_(self.opt_a); amp_scaler.unscale_(self.opt_c)
                nn.utils.clip_grad_norm_(list(self.actor.parameters()),0.5); nn.utils.clip_grad_norm_(list(self.critic.parameters()),0.5)
                amp_scaler.step(self.opt_a); amp_scaler.step(self.opt_c); amp_scaler.update(); self.opt_a.zero_grad(); self.opt_c.zero_grad(); self.losses.append(loss.item())
    def select_segments(self,fn_aug,frac=SELECT_FRAC):
        f=torch.FloatTensor(fn_aug).to(DEVICE)
        with torch.no_grad():
            with autocast(enabled=USE_AMP): ps=F.softmax(self.actor(f),-1)[:,1].cpu().float().numpy()
        return top_k_mask(ps,frac)

# ── AGENT 7: PLI-DAPO ──────────────────────────────────────────────────────────
class PLIDAPOAgent:
    def __init__(self,mu_c,sig2_c,conn_mu,conn_sig2,G=DAPO_G):
        self.actor=mlp_net(AUG_DIM,2); self.critic=mlp_net(AUG_DIM,1)
        self.opt_a=torch.optim.Adam(self.actor.parameters(),lr=ACTOR_LR)
        self.opt_c=torch.optim.Adam(self.critic.parameters(),lr=CRITIC_LR)
        self.mu_c=mu_c; self.sig2_c=sig2_c; self.conn_mu=conn_mu; self.conn_sig2=conn_sig2; self.lam=0.30; self.G=G; self.losses=[]
    def train_subject(self,fn_aug):
        feats=torch.FloatTensor(fn_aug).to(DEVICE); T=len(feats); G=self.G; de=feats[:,:FEAT_DIM]
        fe=feats.unsqueeze(1).expand(-1,G,-1).reshape(-1,AUG_DIM); de_e=de.unsqueeze(1).expand(-1,G,-1).reshape(-1,FEAT_DIM)
        with torch.no_grad():
            with autocast(enabled=USE_AMP): lg=self.actor(fe); vals=self.critic(fe).squeeze(-1)
            d=Categorical(logits=lg); acts=d.sample(); olp=d.log_prob(acts)
            rp=paper_reward(de_e,acts,self.mu_c,self.sig2_c); rc=connectivity_reward(fe,acts,self.conn_mu,self.conn_sig2)
            rews=rp+self.lam*rc; if is_bad(rews): return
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
                amp_scaler.scale(loss).backward(); amp_scaler.unscale_(self.opt_a); amp_scaler.unscale_(self.opt_c)
                nn.utils.clip_grad_norm_(list(self.actor.parameters()),0.5); nn.utils.clip_grad_norm_(list(self.critic.parameters()),0.5)
                amp_scaler.step(self.opt_a); amp_scaler.step(self.opt_c); amp_scaler.update(); self.opt_a.zero_grad(); self.opt_c.zero_grad(); self.losses.append(loss.item())
    def select_segments(self,fn_aug,frac=SELECT_FRAC):
        f=torch.FloatTensor(fn_aug).to(DEVICE)
        with torch.no_grad():
            with autocast(enabled=USE_AMP): ps=F.softmax(self.actor(f),-1)[:,1].cpu().float().numpy()
        return top_k_mask(ps,frac)

# ── AGENT 8: MEGA (BUG-5 FIXED) ───────────────────────────────────────────────
class MEGAAgent:
    def __init__(self,mu_c,sig2_c,conn_mu,conn_sig2,rlhf_model):
        D=MEGA_DIM
        self.actor=mlp_net(D,2); self.critic=mlp_net(D,1)
        self.gat=GATEncoder().to(DEVICE)  # fixed BN
        self.workers=nn.ModuleList([BandWorker() for _ in range(N_BANDS)]).to(DEVICE)
        self.icm=ICM(feat_dim=D).to(DEVICE); self.cont=ContrastiveModule(feat_dim=D).to(DEVICE)
        self.rlhf=rlhf_model; self.her=HERBuffer(cap=100000)
        self.opt_main=torch.optim.AdamW(list(self.actor.parameters())+list(self.critic.parameters())+list(self.gat.parameters())+list(self.workers.parameters()),lr=1e-4,weight_decay=1e-4)
        self.opt_aux=torch.optim.AdamW(list(self.icm.parameters())+list(self.cont.parameters()),lr=3e-4)
        self.sched=torch.optim.lr_scheduler.CosineAnnealingLR(self.opt_main,T_max=N_EPOCHS,eta_min=1e-5)
        self.mu_c=mu_c; self.sig2_c=sig2_c; self.conn_mu=conn_mu; self.conn_sig2=conn_sig2; self.G=DAPO_G; self.losses=[]
    def _build_state(self,fa):
        de=fa[:,:FEAT_DIM]
        with autocast(enabled=USE_AMP): gat_emb=self.gat(de)
        wvotes=torch.cat([F.softmax(self.workers[i](de[:,s]),-1) for i,s in enumerate(BAND_SLICES.values())],dim=-1)
        return torch.cat([fa,gat_emb,wvotes.detach()],-1)
    def _reward(self,mega,acts,mega_n):
        de=mega[:,:FEAT_DIM]
        rp=paper_reward(de,acts,self.mu_c,self.sig2_c)
        rc=connectivity_reward(mega[:,:AUG_DIM],acts,self.conn_mu,self.conn_sig2)
        ri=self.icm.intrinsic_reward(mega,acts,mega_n).detach(); rc2=self.cont.reward(mega).detach()
        with torch.no_grad(): rh=self.rlhf(de); rh=(rh-rh.min())/(rh.max()-rh.min()+1e-6)
        return (rp+0.20*rc+0.10*ri+0.15*rc2+0.15*rh)*acts.float()
    def train_subject(self,fn_aug):
        fa=torch.FloatTensor(fn_aug).to(DEVICE); T=len(fa); G=self.G
        fan=torch.cat([fa[1:],fa[-1:]],0)
        mega=self._build_state(fa); mega_n=self._build_state(fan)
        me=mega.unsqueeze(1).expand(-1,G,-1).reshape(-1,MEGA_DIM); men=mega_n.unsqueeze(1).expand(-1,G,-1).reshape(-1,MEGA_DIM)
        with torch.no_grad():
            with autocast(enabled=USE_AMP): lg=self.actor(me); vals=self.critic(me).squeeze(-1)
            d=Categorical(logits=lg); acts=d.sample(); olp=d.log_prob(acts)
            rews=self._reward(me,acts,men); if is_bad(rews): return
        for i in range(min(T,500)):
            self.her.push(mega[i].cpu().numpy(),acts[i*G].item(),rews[i*G].item(),mega_n[i].cpu().numpy(),self.mu_c,self.sig2_c)
        adv,ret=dapo_adv(rews,vals,T,G)
        for _ in range(N_UPDATES):
            for b in torch.randperm(T*G).split(BATCH_SIZE):
                if len(b)<4: continue
                with autocast(enabled=USE_AMP):
                    lg2=self.actor(me[b]); d2=Categorical(logits=lg2)
                    ratio=(d2.log_prob(acts[b])-olp[b].detach()).exp()
                    l1=ratio*adv[b].detach(); l2=ratio.clamp(1-CLIP_EPS,1+CLIP_EPS)*adv[b].detach()
                    lp=-torch.min(l1,l2).mean()-ENT_COEF*d2.entropy().mean()
                    lp+=BETA_REG*(F.softmax(lg2,-1)[:,1].mean()-SELECT_FRAC)**2
                    lc=F.mse_loss(self.critic(me[b]).squeeze(-1),ret[b].detach()); loss=lp+lc
                if is_bad(loss): continue
                amp_scaler.scale(loss).backward(); amp_scaler.unscale_(self.opt_main)
                nn.utils.clip_grad_norm_(list(self.actor.parameters())+list(self.critic.parameters())+list(self.gat.parameters())+list(self.workers.parameters()),1.0)
                amp_scaler.step(self.opt_main); amp_scaler.update(); self.opt_main.zero_grad(); self.losses.append(loss.item())
        batch=self.her.sample(min(BATCH_SIZE,len(self.her)))
        if batch is not None:
            hs,ha,hr,_=[x.to(DEVICE) for x in batch]
            with autocast(enabled=USE_AMP):
                lph=Categorical(logits=self.actor(hs)).log_prob(ha.long()); hr_=(hr-hr.mean())/(hr.std()+1e-8); hl=-(lph*hr_.detach()).mean()
            if not is_bad(hl):
                amp_scaler.scale(hl).backward(); amp_scaler.step(self.opt_main); amp_scaler.update(); self.opt_main.zero_grad()
        for b in torch.randperm(T).split(BATCH_SIZE):
            if len(b)<4: continue
            mb=mega[b]; mnb=mega_n[b]
            with torch.no_grad(): ab2=Categorical(logits=self.actor(mb)).sample()
            with autocast(enabled=USE_AMP): al=self.icm.loss(mb,ab2,mnb)+self.cont.loss(mb)
            if not is_bad(al):
                amp_scaler.scale(al).backward(); amp_scaler.step(self.opt_aux); amp_scaler.update(); self.opt_aux.zero_grad()
    def step_scheduler(self): self.sched.step()
    def select_segments(self,fn_aug,frac=SELECT_FRAC):
        fa=torch.FloatTensor(fn_aug).to(DEVICE)
        with torch.no_grad():
            mega=self._build_state(fa)
            with autocast(enabled=USE_AMP): ps=F.softmax(self.actor(mega),-1)[:,1].cpu().float().numpy()
        return top_k_mask(ps,frac)

# ── TRAIN LOOP ─────────────────────────────────────────────────────────────────
def train_agent(agent,label,n_epochs=N_EPOCHS,use_conn=False):
    epoch_losses=[]; t0=time.time(); consec_nan=0
    for epoch in tqdm(range(1,n_epochs+1),desc=label):
        indices=list(range(len(subjects_data))); random.shuffle(indices)
        for idx in indices:
            fr,_=subjects_data[idx]; fn=subj_scalers[idx].transform(fr).astype(np.float32)
            if use_conn: fn=augment_connectivity(fn,PLV_PCA,PLI_PCA)
            agent.train_subject(fn)
        if hasattr(agent,"step_scheduler"): agent.step_scheduler()
        if agent.losses:
            recent=float(np.mean(agent.losses[-len(subjects_data)*2:]))
            if not np.isfinite(recent) or abs(recent)>1e4:
                consec_nan+=1; log(f"  WARNING [{label}] Ep {epoch}: bad loss ({consec_nan}/3)")
                if consec_nan>=3: log(f"  EARLY STOP [{label}] epoch {epoch}"); break
            else: consec_nan=0; epoch_losses.append(recent)
        if epoch%20==0:
            elapsed=time.time()-t0; eta=elapsed/epoch*(n_epochs-epoch)
            gpu=torch.cuda.memory_allocated()//1024**2 if DEVICE.type=="cuda" else 0
            lv=epoch_losses[-1] if epoch_losses else float("nan")
            log(f"  [{label}] Ep {epoch:3d}/{n_epochs} | loss={lv:.4f} | GPU={gpu}MB | ETA={eta/60:.1f}min")
        if epoch%50==0: save_ckpt(agent,label,epoch)
    log(f"[{label}] Done in {(time.time()-t0)/60:.1f} min"); return agent,epoch_losses

# ── LOOCV EVAL ─────────────────────────────────────────────────────────────────
def run_loocv(agent_or_none,label="",use_conn=False):
    n=len(subjects_data); accs=[]; f1s=[]
    for ti in range(n):
        Xtr,ytr=[],[]
        for ri in range(n):
            if ri==ti: continue
            fr,lb=subjects_data[ri]; ss=StandardScaler().fit(fr); fn=ss.transform(fr).astype(np.float32)
            if use_conn: fn=augment_connectivity(fn,PLV_PCA,PLI_PCA)
            if agent_or_none is not None:
                mask=agent_or_none.select_segments(fn)
                if mask.sum()<10 or len(np.unique(lb[mask]))<2: mask=np.ones(len(fn),dtype=bool)
                fn=fn[mask]; lb=lb[mask]
            Xtr.append(fn); ytr.append(lb)
        Xtr=np.concatenate(Xtr); ytr=np.concatenate(ytr)
        fr_te,lb_te=subjects_data[ti]; ss_te=StandardScaler().fit(fr_te); Xte=ss_te.transform(fr_te).astype(np.float32)
        if use_conn: Xte=augment_connectivity(Xte,PLV_PCA,PLI_PCA)
        Xtr_de=Xtr[:,:FEAT_DIM]; Xte_de=Xte[:,:FEAT_DIM]
        mc=int(np.bincount(ytr).argmax())
        mlp=train_mlp(Xtr_de,ytr,in_dim=FEAT_DIM); preds=mlp_pred(mlp,Xte_de,mc)
        accs.append(accuracy_score(lb_te,preds)); f1s.append(f1_score(lb_te,preds,average="weighted",zero_division=0))
    m=np.mean(accs)*100; s=np.std(accs)*100; f=np.mean(f1s)*100
    log(f"{label:<38} acc={m:.2f}+-{s:.2f}%  f1={f:.2f}%")
    return np.array(accs),np.array(f1s)

# ── MAIN ───────────────────────────────────────────────────────────────────────
def main():
    log("="*70); log("EMOTION AGENT - 8 RL METHODS - HPC H100 (ALL BUGS FIXED)"); log("="*70)
    log("BUG-5 FIXED: GATEncoder BatchNorm1d(h1=64) not BatchNorm1d(N_CHANNELS=62)")
    results={}; loss_hist={}
    rlhf=pretrain_rlhf(RLHFModel().to(DEVICE),all_norm,mu_t,n=500)
    agents_spec = [
        ("PPO-Paper", lambda: PPOPaperAgent(mu_t,sig2_t),                                   False),
        ("SAC",       lambda: SACAgent(mu_t,sig2_t),                                         False),
        ("DAPO",      lambda: DAPOAgent(mu_t,sig2_t),                                        False),
        ("MARL-HRL",  lambda: MARLHRLAgent(mu_t,sig2_t),                                     False),
        ("Graph-SAC", lambda: GraphSACAgent(mu_t,sig2_t),                                    False),
        ("PLV-PPO",   lambda: PLVPPOAgent(mu_t,sig2_t,conn_mu_t,conn_sig2_t),                True),
        ("PLI-DAPO",  lambda: PLIDAPOAgent(mu_t,sig2_t,conn_mu_t,conn_sig2_t),               True),
        ("MEGA",      lambda: MEGAAgent(mu_t,sig2_t,conn_mu_t,conn_sig2_t,rlhf),             True),
    ]
    trained={}
    for name,factory,use_conn in agents_spec:
        log(f"\n{'='*70}\nTraining [{name}]\n{'='*70}")
        agent,losses=train_agent(factory(),name,use_conn=use_conn)
        trained[name]=(agent,use_conn); loss_hist[name]=losses
    log(f"\n{'='*70}\nEVALUATION - Subject-level LOOCV (15 folds)\n{'='*70}")
    accs,f1s=run_loocv(None,"Baseline (no selection)"); results["Baseline"]={"accs":accs.tolist(),"f1s":f1s.tolist()}
    for name,(agent,use_conn) in trained.items():
        accs,f1s=run_loocv(agent,name,use_conn=use_conn); results[name]={"accs":accs.tolist(),"f1s":f1s.tolist()}
    log(f"\n{'='*70}\nFINAL RESULTS\n{'='*70}")
    for name,res in results.items():
        m=np.mean(res["accs"])*100; s=np.std(res["accs"])*100; f=np.mean(res["f1s"])*100; g=m-64.66
        flag="*" if m>66 else("v" if m>64.66 else " ")
        log(f"{flag} {name:<38} {m:>7.2f}% {f:>7.2f}% {g:>+9.2f}%")
    best=max(results,key=lambda k:np.mean(results[k]["accs"])); best_acc=np.mean(results[best]["accs"])*100
    log(f"\nBEST: {best} -> {best_acc:.2f}%")
    out=RESULT_DIR/"results_8methods.json"
    with open(out,"w") as fh: json.dump({"results":results,"loss_history":{k:[float(v) for v in vs] for k,vs in loss_hist.items()},"best":best,"best_acc":best_acc},fh,indent=2)
    log(f"Saved: {out}")
    colors=["#888780","#3B8BD4","#1D9E75","#7F77DD","#D85A30","#BA7517","#E84393","#00CED1","#FF6347"]
    fig,axes=plt.subplots(1,2,figsize=(18,6))
    ax=axes[0]
    for (name,ls),c in zip(loss_hist.items(),colors[1:]):
        if ls: sm=np.convolve(ls,np.ones(5)/5,mode="valid"); ax.plot(sm,label=name,color=c,linewidth=1.5)
    ax.set_title("Training Loss"); ax.set_xlabel("Epoch"); ax.legend(fontsize=8)
    ax=axes[1]; names=list(results.keys()); means=[np.mean(results[n]["accs"])*100 for n in names]; stds=[np.std(results[n]["accs"])*100 for n in names]
    ax.bar(names,means,yerr=stds,capsize=4,color=colors[:len(names)],alpha=0.85)
    ax.axhline(64.66,color="red",linestyle="--",linewidth=1.2,label="Paper 64.66%")
    ax.set_ylabel("Accuracy (%)"); ax.set_title("8 RL Methods - SEED-IV LOOCV"); ax.legend(fontsize=8); ax.set_ylim(0,82)
    ax.set_xticklabels(names,rotation=30,ha="right",fontsize=8); plt.tight_layout()
    plt.savefig(PLOT_DIR/"results_8methods.png",dpi=150,bbox_inches="tight"); plt.close()
    log(f"Plot saved.")

if __name__=="__main__":
    main()
