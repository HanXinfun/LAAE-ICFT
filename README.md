修改config.py中exp输出文件夹以对比参数

conda activate mamba

- [ ] train_AAE()
python main_3djit.py --train_aae

- [ ] encoding()
python main_3djit.py --enc
python main_3djit.py --enc_test

- [ ] train_LDM()
python main_3djit.py --train_ldm
python main_3djit.py --test_ldm

- [ ] generatation()
python main.py --gen