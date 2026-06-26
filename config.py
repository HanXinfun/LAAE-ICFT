import torch

device = "cuda:1" if torch.cuda.is_available() else "cpu"

image_size = 28 # 112/4=28
num_classes = 3 # pet1:4 ; pet2:3

learning_rate = 1e-4    
batch_size = 2 
numworker = 2   
epochs = 1000   

#### hjx new ####
manifold_mode = "sphere"   
dz_base = 32               # discriminator width 32/16/8
latent_dim = 4
Lambda = 100

ema_decay = 0.9999   
jit_steps = 10             
extra_cond_dim = 3         # ablation extra_cond: 0/3
#### hjx ####



whole_Abeta = "./data2/whole_Abeta_112"
whole_MRI = "./data2/whole_MRI_112"


#### hjx ####
exp_aae = "exp_128_112_epoch1000_newaae/" 
exp_ldm = "exp_128_112_epoch1000_jit3d_rawlatent_labelfix/" 
#### hjx ####


#### hjx ####
latent_Abeta = "./data2/latent_Abeta/latent_Abeta_112_newaae_dim1/"
#### hjx ####

#### hjx ####
syn_Abeta = "./data2/syn_Abeta/syn_Abeta_testjit3d_cfg1_step10_newaae_ablation/"
#### hjx ####




path = "./data2/whole_Abeta_112/002S4213.nii.gz"
gpus = [1]

CHECKPOINT_AAE = "result/"+exp_aae+"AAE.pth.tar"
CHECKPOINT_JiT = "result/"+exp_ldm+"JiT.pth.tar"

train = "data_info/train.txt"
validation = "data_info/val.txt"
test = "data_info/test.txt" ## hjx class4:test4