#!/bin/bash

# custom config
DATA=$1
DATASET=$2
SHOTS=$3  # number of shots (1, 2, 4, 8, 16)
MODEL=$4
NCTX=9418
CSC=False
CTP=end

METHOD=BiomedCoOp
TRAINER=BiomedCoOpAttractor
for SEED in 4; do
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
        TRAINER.KGCOOP.N_CTX ${NCTX} \
        TRAINER.KGCOOP.CSC ${CSC} \
        TRAINER.KGCOOP.CLASS_TOKEN_POSITION ${CTP} \
        DATASET.NUM_SHOTS ${SHOTS}
done
