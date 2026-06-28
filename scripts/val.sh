
input_dir=(
    /adv/to/paths/
)   
gpu=0
for d in ${input_dir[@]}; do
    CUDA_VISIBLE_DEVICES=$gpu python val.py --input_dir $d --target_attack --batch_size 10 --asr_csv ./results/asr.csv
done

