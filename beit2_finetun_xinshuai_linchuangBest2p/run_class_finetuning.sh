CUDA_VISIBLE_DEVICES=7 python -m torch.distributed.launch --nproc_per_node=1 run_class_finetuning.py \
        --nb_classes 2 \
        --output_dir /data/tanqiao/results_finetun_ptb_linchuang/ \
        --log_dir /data/tanqiao/results_finetun_ptb_linchuang/ \
        --model beit_base_patch16_ECG \
        --weight_decay 0.05 \
        --batch_size 128 \
        --lr 5e-5 \
        --update_freq 1 \
        --warmup_epochs 20 \
        --epochs 175 \
        --layer_decay 0.75 \
        --drop_path 0.1 \
        --mixup 0. \
        --cutmix 0. \
        --imagenet_default_mean_and_std \
        --dist_eval \
        --save_ckpt_freq 10 



nohup bash -c "CUDA_VISIBLE_DEVICES=2,4 python -m torch.distributed.launch --nproc_per_node=2 run_class_finetuning.py \
        --nb_classes 2 \
        --output_dir /data/tanqiao/results_finetun_ptb_linchuang/ \
        --log_dir /data/tanqiao/results_finetun_ptb_linchuang/ \
        --model beit_base_patch16_ECG \
        --weight_decay 0.05 \
        --batch_size 128 \
        --lr 5e-5 \
        --update_freq 1 \
        --warmup_epochs 20 \
        --epochs 175 \
        --layer_decay 0.75 \
        --drop_path 0.1 \
        --mixup 0. \
        --cutmix 0. \
        --imagenet_default_mean_and_std \
        --dist_eval \
        --save_ckpt_freq 10 "  &> output.log &
