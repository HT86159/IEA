# Replace CSV_FILE with path to dev_dataset.csv or final_dataset.csv
CSV_FILE=dev_dataset.csv
# Replace OUTPUT_DIR with path to directory where all images should be stored
OUTPUT_DIR=/home/zhou/data/liyi/data/nnipsgame2017_dataset/
# Download images
python download_images.py --input_file=${CSV_FILE} --output_dir=${OUTPUT_DIR}