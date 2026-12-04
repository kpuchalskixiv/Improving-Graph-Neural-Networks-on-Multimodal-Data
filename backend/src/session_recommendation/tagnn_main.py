#!/usr/bin/env python36
"""
Created on July, 2018

@author: Tangrizzly
"""

import os
import pickle

import pytorch_lightning as pl
import torch
import wandb
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import WandbLogger
from torch.utils.data import DataLoader

from session_recommendation.parser import parser
from session_recommendation.paths import DATASETS_DIR
from session_recommendation.srgnn_datasets import SRGNN_Map_Dataset, SRGNN_sampler
from session_recommendation.tagnn_model import TAGNN_model
from session_recommendation.utils import calculate_embeddings, get_dataset, split_validation

_DATALOADER_WORKERS = max((os.cpu_count() or 2) - 2, 0)


def main(flags_str=""):
    opt = parser.parse_args(flags_str.split() if flags_str else None)
    print(opt)

    assert opt.lr_dc_step < opt.patience, (
        "lr decrease patience is bigger or equal to early stopping patience. Please change either or both"
    )

    torch.set_float32_matmul_precision("medium")
    with open(f"{DATASETS_DIR}/{opt.dataset}/train.txt", "rb") as file:
        train_data = pickle.load(file)
    train_data, valid_data = split_validation(train_data, opt.valid_portion)

    if opt.dataset == "amazon_cd":
        n_node = 157661 + 1
    elif opt.dataset == "amzaon_Baby_Products":
        n_node = 89555 + 1
    elif opt.dataset == "amzaon_Musical_Instruments":
        n_node = 68465 + 1
    elif opt.dataset == "diginetica":
        n_node = 43098
    elif opt.dataset == "yoochoose1_64" or opt.dataset == "yoochoose1_4":
        n_node = 37484
    elif opt.dataset == "yoochoose_nonspecial":
        n_node = 37853 + 1
    elif opt.dataset == "yoochoose_custom":
        n_node = 28583
    elif opt.dataset == "yoochoose_custom_augmented":
        n_node = 27809
    elif opt.dataset == "yoochoose_custom_augmented_5050":
        n_node = 27807
    elif opt.dataset == "otto-recsys":
        n_node = 19679 + 1
    else:
        n_node = 310

    embeddings = None
    if opt.pretrained_embeddings:
        with open(f"{DATASETS_DIR}/{opt.dataset}/yoo_df.txt", "rb") as file:
            clicks_df = pickle.load(file)
        with open(f"{DATASETS_DIR}/{opt.dataset}/items_in_train.txt", "rb") as file:
            items_in_train = pickle.load(file)
        with open(f"{DATASETS_DIR}/{opt.dataset}/item2id.txt", "rb") as file:
            item2id = pickle.load(file)

        embeddings = calculate_embeddings(opt, clicks_df, items_in_train, item2id, n_node, epochs=10)
        print("embeddingas calculated")
        del clicks_df
        del items_in_train
        del item2id

    train_dataset = get_dataset(opt, train_data, shuffle=True)
    del train_data
    val_dataset = SRGNN_Map_Dataset(valid_data)
    del valid_data

    train_dataloader = DataLoader(
        train_dataset,
        num_workers=_DATALOADER_WORKERS,
        sampler=SRGNN_sampler(train_dataset, opt.batchSize, shuffle=True, drop_last=False),
    )
    val_dataloader = DataLoader(
        val_dataset,
        num_workers=_DATALOADER_WORKERS,
        sampler=SRGNN_sampler(val_dataset, opt.batchSize, shuffle=False, drop_last=False),
    )

    model = TAGNN_model(opt, n_node, init_embeddings=embeddings, name="TAGNN", **(opt.__dict__))
    wandb_logger = WandbLogger(project="GNN_master", entity="kpuchalskixiv", log_model=True)

    trainer = pl.Trainer(
        max_epochs=60,
        limit_train_batches=train_dataset.length // opt.batchSize,
        limit_val_batches=val_dataset.length // opt.batchSize,
        callbacks=[
            EarlyStopping(monitor="val_hit", patience=opt.patience, mode="max", check_finite=True),
            LearningRateMonitor(),
            ModelCheckpoint(monitor="val_loss", mode="min"),
        ],
        logger=wandb_logger,
    )
    run = wandb.init(project="GNN_master")
    if run is None:
        raise RuntimeError("W&B run failed to start")
    wandb.define_metric("val_loss", summary="min")
    wandb.define_metric("val_hit", summary="max")
    wandb.define_metric("val_mrr", summary="max")
    trainer.fit(model=model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)
    run_id = run.id
    print("Finished training. Run id: ", run_id)
    wandb.finish()
    return run_id


if __name__ == "__main__":
    main()
