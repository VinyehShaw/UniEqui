#!/bin/bash

# custom config
DATA=$1
DATASET=$2
SHOTS=$3  # number of shots (1, 2, 4, 8, 16)
MODEL=${4:-BiomedCLIP}
NCTX=4
CSC=False
CTP=end

METHOD=vMFCoOp
TRAINER=vMFCoOp
for SEED in 1 2 3; do
    DIR=output/${DATASET}/shots_${SHOTS}/${TRAINER}/nctx${NCTX}_csc${CSC}_ctp${CTP}/seed${SEED}

    # Remove old directory if exists
    if [ -d "$DIR" ]; then
        echo "Directory $DIR exists — removing to overwrite."
        rm -rf "$DIR"
    fi

    # Create output directory
    mkdir -p "$DIR"

    # Run training
    python train.py \
        --root ${DATA} \
        --seed ${SEED} \
        --trainer ${TRAINER} \
        --dataset-config-file configs/datasets/${DATASET}.yaml \
        --config-file configs/trainers/${METHOD}/few_shot/${DATASET}.yaml \
        --output-dir ${DIR} \
        TRAINER.VMFCOOP.N_CTX ${NCTX} \
        TRAINER.VMFCOOP.CSC ${CSC} \
        TRAINER.VMFCOOP.CLASS_TOKEN_POSITION ${CTP} \
        DATASET.NUM_SHOTS ${SHOTS}
done
