#!/bin/bash
# custom config

DATA=$1
DATASET=$2
MODEL=$3
METHOD=BiomedCoOp
TRAINER=BiomedCoOp_${MODEL}

SHOTS=16
LOADEP=50
CTP=end
CSC=False
NCTX=4
SUB_base=base
SUB_novel=new

for SEED in 9418 88 42; do
    # Training phase output directory
    COMMON_DIR=${DATASET}/shots_${SHOTS}/${TRAINER}/nctx${NCTX}_csc${CSC}_ctp${CTP}/seed${SEED}
    TRAIN_DIR=output/base2new/train_${SUB_base}/${COMMON_DIR}

    # Clean old results and create directory
    if [ -d "$TRAIN_DIR" ]; then
        echo "Directory $TRAIN_DIR exists — removing to overwrite."
        rm -rf "$TRAIN_DIR"
    fi
    mkdir -p "$TRAIN_DIR"

    # Run training
    python train.py \
        --root ${DATA} \
        --seed ${SEED} \
        --trainer ${TRAINER} \
        --dataset-config-file configs/datasets/${DATASET}.yaml \
        --config-file configs/trainers/${METHOD}/base_to_novel/${DATASET}.yaml \
        --output-dir ${TRAIN_DIR} \
        DATASET.NUM_SHOTS ${SHOTS} \
        DATASET.SUBSAMPLE_CLASSES ${SUB_base}

    # Testing phase output directory
    MODEL_DIR=${TRAIN_DIR}
    TEST_DIR=output/base2new/test_${SUB_novel}/${COMMON_DIR}

    # Clean old results and create directory
    if [ -d "$TEST_DIR" ]; then
        echo "Directory $TEST_DIR exists — removing to overwrite."
        rm -rf "$TEST_DIR"
    fi
    mkdir -p "$TEST_DIR"

    # Run testing (eval-only)
    python train.py \
        --root ${DATA} \
        --seed ${SEED} \
        --trainer ${TRAINER} \
        --dataset-config-file configs/datasets/${DATASET}.yaml \
        --config-file configs/trainers/${METHOD}/base_to_novel/${DATASET}.yaml \
        --output-dir ${TEST_DIR} \
        --model-dir ${MODEL_DIR} \
        --load-epoch ${LOADEP} \
        --eval-only \
        DATASET.NUM_SHOTS ${SHOTS} \
        DATASET.SUBSAMPLE_CLASSES ${SUB_novel}
done
