#!/bin/bash
#SBATCH --job-name=tapcdp_16_measure_r3
#SBATCH --account=cminds_anandi
#SBATCH --partition=cn4_mangala
#SBATCH --qos=mangala
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8          ## max allowed on cn4_mangala
#SBATCH --mem=90G                 ## <= 90G per GPU
#SBATCH --time=16:00:00
#SBATCH --output=results/logs/%x_%j.out
#SBATCH --error=results/logs/%x_%j.err

# Third revision, measurements on the trained models (about 4-5 h). Submit with a dependency on jobs 14 (both
# shards) and 15:  sbatch --dependency=afterany:<14a>:<14b>:<15> revision/job16_measure_round3.sh
# Each step writes its own file and skips nothing silently; a failing step does not stop the later ones.
#  1 per-image test predictions of the published torchvision ResNet-50 (paired tests)
#  2 CIFAR-10 rate-accuracy of the retrained Xu gate (static masks from the validation split)
#  3 encoder controls on ImageNet (std 4:2:0 / 4:4:4, masked 4:4:4 with shared and separate chroma tables,
#    masked 4:2:0, own masks), excluded-band statistics, coefficient discrepancy per band
#  4 end-to-end latency/throughput from JPEG bytes to predictions (Q = 90 and 50)
#  5 bitstream evaluation of the std-floor and ConvNeXt-T / Swin-T models (Imagenette) and the ImageNet floor run
cd "$SLURM_SUBMIT_DIR"
source revision/config.sh
activate_env
export PYTHONUNBUFFERED=1
echo "Job started at: $(date) on $(hostname), GPUs: ${CUDA_VISIBLE_DEVICES:-none}"
cd "$RESULTS_DIR"
finished() { for d in "$@"; do [ -f "$d/result.json" ] && echo "$d"; done; return 0; }
# The full-size ImageNet copy was lost with the old folder; the 256-px copy (shorter side 256) gives the same
# resize-256 / centre-crop-224 test images, after one extra JPEG round trip at preparation time.
EVAL_ROOT="$IMAGENET_ROOT"; [ -d "$EVAL_ROOT/val" ] || EVAL_ROOT="$IMAGENET_FT_ROOT"
echo "ImageNet test images from $EVAL_ROOT/val"
step() { echo "==== $(date '+%H:%M:%S') $*"; }

step "1 predictions of older ImageNet runs"
python "$KIT_DIR/predict.py" --runs $(finished runs/imagenet_resnet50_*) --data_root "$EVAL_ROOT" --workers 7 || echo "step 1 FAILED"

step "2 CIFAR-10 rate-accuracy of the retrained Xu gate (validation-derived static masks)"
XU42=$(finished runs/cifar10_resnet18_xugate_*_seed42)
python "$KIT_DIR/rate_accuracy.py" --dataset cifar10 --data_root "$CIFAR_ROOT" --runs $XU42 \
  --qualities 10 30 50 70 90 --workers 7 --out rate_accuracy_cifar10_xuval.json || echo "step 2b FAILED"
python "$KIT_DIR/rate_accuracy.py" --dataset cifar10 --data_root "$CIFAR_ROOT" --runs $XU42 \
  --qualities 1 2 3 5 7 --workers 7 --out rate_accuracy_cifar10_lowq_xuval.json || echo "step 2c FAILED"

step "3 encoder controls (ImageNet)"
D="ycbcr_jpeg_stemnopool_dctnorm_e16"
EC=$(finished runs/imagenet_resnet50_pixel_e0_seed42 runs/imagenet_resnet50_pixel_e16_seed42 \
     runs/imagenet_resnet50_pixel_reinitstem_e16_seed42 runs/imagenet_resnet50_lowfreq_k24_${D}_seed* \
     runs/imagenet_resnet50_none_${D}_seed* runs/imagenet_resnet50_topk_k24_${D}_seed*)
python "$KIT_DIR/encoder_controls.py" --dataset imagenet --data_root "$EVAL_ROOT" --runs $EC \
  --qualities 10 30 50 70 90 --workers 7 --out encoder_controls_imagenet || echo "step 3 FAILED"

step "4 end-to-end benchmark"
for q in 90 50; do
  python "$KIT_DIR/e2e_bench.py" --data_root "$EVAL_ROOT" --quality $q --workers 7 \
    --lowfreq_run runs/imagenet_resnet50_lowfreq_k24_${D}_seed42 --none_run runs/imagenet_resnet50_none_${D}_seed42 \
    --out e2e_bench_q$q.json || echo "step 4 (Q=$q) FAILED"
done

step "5 bitstream evaluation of the new models"
NE=$(finished runs/imagenette_resnet50_none_ycbcr_jpeg*_dctnorm*_e20_seed* runs/imagenette_convnext_tiny_*ycbcr_jpeg*_seed* \
     runs/imagenette_swin_t_*ycbcr_jpeg*_seed* runs/imagenette_convnext_tiny_pixel*_seed* runs/imagenette_swin_t_pixel*_seed*)
python "$KIT_DIR/eval_bitstream.py" --dataset imagenette --data_root "$IMAGENETTE_ROOT" --runs $NE --qualities 50 90 \
  --workers 7 --out bitstream_eval_imagenette_round3.json || echo "step 5a FAILED"
IN=$(finished runs/imagenet_resnet50_none_ycbcr_jpeg_dctnorm_e16_seed42 runs/imagenet_resnet50_none_ycbcr_jpeg_dctnorm_floor4_e16_seed42)
python "$KIT_DIR/eval_bitstream.py" --dataset imagenet --data_root "$EVAL_ROOT" --runs $IN --qualities 10 30 50 70 90 \
  --workers 7 --out bitstream_eval_imagenet_floor.json || echo "step 5b FAILED"
echo "Job ended at: $(date)"
