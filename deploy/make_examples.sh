#!/usr/bin/env zsh
# Render the Space's example pages with ecg-image-kit from held-out PTB-XL records (fold 10, CC-BY 4.0).
# Nothing here comes from the competition images.
#
#   deploy/make_examples.sh <ptbxl root> <patched ecg-image-kit checkout> [out dir]
#
# Needs the ecg-image-kit environment (see scripts/setup_ecg_image_kit.sh). Output: <out>/*.jpg
set -euo pipefail
PTBXL=${1:A}; KIT=${2:A}/codes/ecg-image-generator; OUT=${3:-artifacts/space_examples}
OUT=${OUT:A}; TMP=$(mktemp -d); mkdir -p $OUT

render() {  # name ecg_id columns full_mode [extra kit flags...]
  local name=$1 id=$(printf %05d $2) cols=$3 full=$4; shift 4
  local rec=$PTBXL/records500/${id[1,2]}000/${id}_hr
  mkdir -p $TMP/$name/in $TMP/$name/out && cp $rec.dat $rec.hea $TMP/$name/in/
  (cd $KIT && python gen_ecg_images_from_data_batch.py -i $TMP/$name/in -o $TMP/$name/out -se 11 -r 200 \
     --num_columns $cols --full_mode $full --calibration_pulse 1 --store_config 1 "$@" > $TMP/$name.log 2>&1)
  python -c "import cv2, sys; cv2.imwrite(sys.argv[2], cv2.imread(sys.argv[1]), [cv2.IMWRITE_JPEG_QUALITY, 92])" \
     $TMP/$name/out/${id}_hr-0.png $OUT/$name.jpg
  echo "$name <- PTB-XL $2"
}

render afib_3x4+II_photo  8215 4 II --print_header --wrinkles --augment -rot 3 -noise 20 --random_grid_color  # AFIB
render mi_6x2+II         15865 2 II --augment -rot 2 -noise 10                                               # AMI
render normal_12x1          57 1 None --standard_grid_color 5                                                # NORM
render mi_lvh_3x4+3R       274 4 II,V1,V5 --print_header --random_grid_color                                 # ASMI, LVH, ISC_
rm -rf $TMP
