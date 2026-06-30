CUDA_VISIBLE_DEVICES=7 python -m torch.distributed.launch --nproc_per_node=1 run_beitv2_predict4.py \
        --nb_classes 12 \
        --output_dir /data/tanqiao/result_predict_ecgshaoxing/ \
        --log_dir  /data/tanqiao/result_predict_ecgshaoxing/ \
        --eval_data_path /data/ecg_model_data/ver3/numpy_data/shaoxing_numpy_data/ \
        --model beit_base_patch16_ECG \
        --finetune  /data/tanqiao/results_finetun_shaoxing/checkpoint-best.pth \
        --dist_eval  