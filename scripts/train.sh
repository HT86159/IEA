attack_name=IEA
output_dir="./results/${attack_name}"
model_name="vit_base_patch16_224"

# resnet50 vit_base_patch16_224
CUDA_VISIBLE_DEVICES=1 python main.py --attack_name $attack_name --output_dir $output_dir --model_name $model_name

