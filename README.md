Our model is developed based on mmpretrain, mmdetection and mmrazor. Therefore, you need to set up the corresponding dependency environment for these three.\
conda create --name openmmlab python=3.8 -y\
conda activate openmmlab\
conda install pytorch torchvision -c pytorch\
pip install -U openmim\
mim install mmengine\
mim install "mmcv>=2.0.0"\
pip install -U openmim && mim install "mmpretrain>=1.0.0rc6"\
mim install mmdet\
pip install "mmrazor>=1.0.0"\

Run the command\
1：Supernet pre-training\
./tools/dist_train.sh pest-rcnas/pest_shufflenet_supernet_8xb128_in1k.py\
2: Search for subnet on the trained supernet\
./tools/dist_train.sh pest-rcnas/pest_shufflenet_search_ensemble_predictor_8xb128_in1k.py\
3: Subnet retraining \
./tools/dist_train.sh pest-rcnas/pest_shufflenet_subnet_8xb128_in1k.py\
4: Detection training\
./tools/dist_train.sh pest-rcnas/ld_pest-gflv1-r50_fpn_1x_coco.py\
