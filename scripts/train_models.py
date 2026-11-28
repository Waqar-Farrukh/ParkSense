import os, random, json, time
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from tqdm import tqdm
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog
import joblib

SEED=42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE="cuda" if torch.cuda.is_available() else "cpu"

def make_splits(df):
    
    gss1=GroupShuffleSplit(n_splits=1,test_size=0.15,random_state=SEED)
    trainval_idx,test_idx=next(gss1.split(df,df.label,groups=df.group))
    trainval=df.iloc[trainval_idx].copy(); test=df.iloc[test_idx].copy()
    gss2=GroupShuffleSplit(n_splits=1,test_size=0.1765,random_state=SEED)
    tr_idx,val_idx=next(gss2.split(trainval,trainval.label,groups=trainval.group))
    train=trainval.iloc[tr_idx].copy(); val=trainval.iloc[val_idx].copy()
    return train.reset_index(drop=True),val.reset_index(drop=True),test.reset_index(drop=True)

class CropDataset(Dataset):
    def __init__(self,df,train=False,img_size=96):
        self.df=df.reset_index(drop=True)
        self.tf=transforms.Compose([
            transforms.Resize((img_size,img_size)),
            transforms.RandomHorizontalFlip(p=0.5) if train else transforms.Lambda(lambda x:x),
            transforms.ColorJitter(brightness=0.12,contrast=0.12) if train else transforms.Lambda(lambda x:x),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        row=self.df.iloc[i]
        img=Image.open(row.crop_path).convert("RGB")
        return self.tf(img),int(row.label)

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.net(x)

def evaluate(model,loader):
    model.eval(); ys=[]; preds=[]; probs=[]
    with torch.no_grad():
        for x,y in loader:
            x=x.to(DEVICE)
            logits=model(x)
            p=torch.softmax(logits,dim=1)[:,1].cpu().numpy()
            preds.extend((p>=0.5).astype(int)); probs.extend(p); ys.extend(y.numpy())
    precision,recall,f1,_=precision_recall_fscore_support(ys,preds,average="binary",zero_division=0)
    return {"accuracy":accuracy_score(ys,preds),"precision":precision,"recall":recall,"f1":f1,
            "roc_auc":roc_auc_score(ys,probs) if len(set(ys))==2 else float("nan"),
            "confusion_matrix":confusion_matrix(ys,preds).tolist()}

def train_torch_model(model,train_df,val_df,epochs=4,batch_size=128,lr=1e-3,save_path="models/model.pt"):
    Path(save_path).parent.mkdir(parents=True,exist_ok=True)
    train_loader=DataLoader(CropDataset(train_df,True),batch_size=batch_size,shuffle=True,num_workers=2,pin_memory=True)
    val_loader=DataLoader(CropDataset(val_df,False),batch_size=batch_size,shuffle=False,num_workers=2,pin_memory=True)
    model=model.to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    criterion=nn.CrossEntropyLoss()
    scaler=torch.amp.GradScaler("cuda",enabled=DEVICE=="cuda")
    best=-1
    history=[]
    for epoch in range(epochs):
        model.train(); total=0; correct=0; loss_sum=0
        for x,y in tqdm(train_loader,desc=f"Epoch {epoch+1}/{epochs}"):
            x,y=x.to(DEVICE),y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",enabled=DEVICE=="cuda"):
                logits=model(x); loss=criterion(logits,y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            loss_sum+=loss.item()*len(y); correct+=(logits.argmax(1)==y).sum().item(); total+=len(y)
        metrics=evaluate(model,val_loader)
        history.append({"epoch":epoch+1,"train_loss":loss_sum/max(total,1),"train_accuracy":correct/max(total,1),**{k:v for k,v in metrics.items() if k!="confusion_matrix"}})
        print(history[-1])
        if metrics["f1"]>best:
            best=metrics["f1"]
            torch.save({"state_dict":model.state_dict(),"metrics":metrics,"architecture":model.__class__.__name__},save_path)
    return pd.DataFrame(history),best

def hog_features(df,limit=20000):
    sample=df.groupby("label",group_keys=False).apply(
        lambda x:x.sample(min(len(x),limit//2),random_state=SEED)
    ).reset_index(drop=True)
    X=[]
    for p in tqdm(sample.crop_path,desc="HOG features"):
        im=np.array(Image.open(p).convert("RGB").resize((96,96)))
        X.append(hog(im,orientations=9,pixels_per_cell=(8,8),cells_per_block=(2,2),channel_axis=2))
    return np.asarray(X,dtype=np.float32),sample.label.to_numpy(),sample

def run_hog_svm(train_df,val_df,test_df,limit=20000):
    X,y,sample=hog_features(train_df,limit=limit)
    clf=make_pipeline(StandardScaler(),LinearSVC(class_weight="balanced",random_state=SEED))
    clf.fit(X,y)
    def feats(df):
        out=[]
        for p in tqdm(df.crop_path,desc="HOG eval"):
            im=np.array(Image.open(p).convert("RGB").resize((96,96)))
            out.append(hog(im,orientations=9,pixels_per_cell=(8,8),cells_per_block=(2,2),channel_axis=2))
        return np.asarray(out,dtype=np.float32)
    Xv=feats(val_df); Xt=feats(test_df)
    val_pred=clf.predict(Xv); test_pred=clf.predict(Xt)
    def simple(y,p):
        pr,re,f1,_=precision_recall_fscore_support(y,p,average="binary",zero_division=0)
        return {"accuracy":accuracy_score(y,p),"precision":pr,"recall":re,"f1":f1}
    os.makedirs("models",exist_ok=True); joblib.dump(clf,"models/hog_svm.joblib")
    return simple(val_df.label.to_numpy(),val_pred),simple(test_df.label.to_numpy(),test_pred)

def build_resnet18():
    try: model=models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    except Exception: model=models.resnet18(weights=None)
    model.fc=nn.Linear(model.fc.in_features,2)
    return model
