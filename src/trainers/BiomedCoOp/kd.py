# Diffusion maps

import os.path as osp
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler
from dassl.metrics import compute_accuracy
from trainers.prompt_templates import BIOMEDCOOP_TEMPLATES
from open_clip import create_model_from_pretrained, get_tokenizer


class TextEncoder(nn.Module):
    def __init__(self, biomedclip_model):
        super().__init__()
        self.model = biomedclip_model
        self.dtype = biomedclip_model.text.transformer.dtype

    def forward(self, prompts, tokenized_prompts):
        # prompts: [batch_or_ncls, seq_len, dim_text]
        # tokenized_prompts: [batch_or_ncls, seq_len]
        x = self.model.encode_text(prompts, True, tokenized_prompts)
        return x  # [batch_or_ncls, dim_text]


class PromptLearner(nn.Module):
    def __init__(self, cfg, classnames, biomedclip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.TRAINER.BIOMEDCOOP.N_CTX
        ctx_init = cfg.TRAINER.BIOMEDCOOP.CTX_INIT
        dtype = biomedclip_model.text.transformer.dtype
        ctx_dim = 768
        clip_imsize = 224
        cfg_imsize = cfg.INPUT.SIZE[0]
        self.tokenizer = get_tokenizer(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        assert (
            cfg_imsize == clip_imsize
        ), f"cfg_imsize ({cfg_imsize}) must equal clip_imsize ({clip_imsize})"

        # 1) Initialize learnable context vectors
        if ctx_init and n_ctx == 4:
            ctx_init = ctx_init.replace("_", " ")
            prompt = self.tokenizer(ctx_init)
            with torch.no_grad():
                embedding = biomedclip_model.text.transformer.embeddings.word_embeddings(
                    prompt
                ).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            if cfg.TRAINER.BIOMEDCOOP.CSC:
                print("Initializing class-specific contexts")
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype)
            else:
                print("Initializing a generic context")
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        print(f'Initial text context: "{prompt_prefix}"')
        print(f"Number of context words (tokens) for Language prompting: {n_ctx}")
        self.ctx = nn.Parameter(ctx_vectors)

        # 2) Prepare classnames and token lengths
        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(self.tokenizer(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]
        tokenized_prompts = torch.cat([self.tokenizer(p) for p in prompts])  # [n_cls, seq_len]

        # 3) Build frozen BiomedCLIP to compute fixed_embeddings
        biomedclip_model_temp, _ = create_model_from_pretrained(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        biomedclip_model_temp = biomedclip_model_temp.float().eval().cuda()

        all_teacher_features = []
        with torch.no_grad():
            for i in range(cfg.TRAINER.BIOMEDCOOP.N_PROMPTS):
                x_tokenized = torch.cat(
                    [
                        self.tokenizer(BIOMEDCOOP_TEMPLATES[classname][i])
                        for classname in classnames
                    ]
                ).cuda()  # [n_cls, seq_len]
                text_features = biomedclip_model_temp.encode_text(x_tokenized)  # [n_cls, dim]
                all_teacher_features.append(text_features.unsqueeze(1))  # [n_cls, 1, dim]

        # fixed_embeddings: [n_cls, n_prompts, dim]
        self.fixed_embeddings = torch.cat(all_teacher_features, dim=1)

        # 4) Register token_prefix / token_suffix to construct prompts
        with torch.no_grad():
            embedding = biomedclip_model.text.transformer.embeddings.word_embeddings(
                tokenized_prompts
            ).type(dtype)
        self.register_buffer("token_prefix", embedding[:, :1, :])  # [n_cls, 1, dim]
        self.register_buffer(
            "token_suffix", embedding[:, 1 + n_ctx :, :]
        )  # [n_cls, seq_len-1-n_ctx, dim]

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # [n_cls, seq_len]
        self.name_lens = name_lens
        self.class_token_position = cfg.TRAINER.BIOMEDCOOP.CLASS_TOKEN_POSITION

        # ----------- Diffusion map to build attractor embeddings -------------
        # Flatten fixed_embeddings to [n_cls*n_pr, dim]
        n_pr = self.fixed_embeddings.shape[1]
        feats = self.fixed_embeddings.view(n_cls * n_pr, -1).cpu().numpy()  # [n_cls*n_pr, dim]

        # 4.1 Compute Gaussian affinity matrix K
        def compute_rbf_affinity(X, epsilon=None):
            # Compute squared Euclidean distance
            sq_dists = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2)
            if epsilon is None:
                # If epsilon not provided, use median distance as bandwidth
                epsilon = np.median(sq_dists)
            return np.exp(-sq_dists / (epsilon + 1e-8))  # Gaussian RBF

        K = compute_rbf_affinity(feats)  # [N, N], N = n_cls * n_pr

        # 4.2 Normalize to obtain Markov matrix P = D^{-1} K (random walk operator)
        row_sums = np.sum(K, axis=1, keepdims=True)  # [N, 1]
        P = K / (row_sums + 1e-8)  # [N, N]

        # 4.3 Eigendecomposition, take top 2 non-trivial eigenvectors
        eigvals, eigvecs = np.linalg.eig(P)
        idx = np.argsort(-eigvals.real)
        psi1 = eigvecs[:, idx[1]].real
        psi2 = eigvecs[:, idx[2]].real
        lambda1 = eigvals.real[idx[1]]
        lambda2 = eigvals.real[idx[2]]
        diffusion_coords = np.stack([lambda1 * psi1, lambda2 * psi2], axis=1)  # [N, 2]

        # 4.4 For each class, compute weighted average in original feature space based on diffusion coordinates
        class_attractor = torch.zeros(n_cls, feats.shape[1], dtype=torch.float32)
        for c in range(n_cls):
            start = c * n_pr
            end = start + n_pr
            coords = diffusion_coords[start:end]  # [n_pr, 2]
            weights = np.linalg.norm(coords, axis=1) + 1e-8  # [n_pr]
            weights = weights / weights.sum()
            weighted_feat = np.sum(feats[start:end] * weights[:, None], axis=0)  # [dim]
            weighted_feat = weighted_feat / (np.linalg.norm(weighted_feat) + 1e-8)
            class_attractor[c] = torch.from_numpy(weighted_feat)

        class_attractor = class_attractor.cuda()  # [n_cls, dim]
        self.register_buffer("attractor_embeddings", class_attractor)
        # ----------------------------------------------------------------

    def construct_prompts(self, ctx, prefix, suffix):
        prefix = self.token_prefix
        suffix = self.token_suffix

        if self.class_token_position == "end":
            prompts = torch.cat([prefix, ctx, suffix], dim=1)

        elif self.class_token_position == "middle":
            half_n_ctx = self.n_ctx // 2
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i_half1 = ctx[i : i + 1, :half_n_ctx, :]
                ctx_i_half2 = ctx[i : i + 1, half_n_ctx:, :]
                prompt = torch.cat(
                    [prefix_i, ctx_i_half1, class_i, ctx_i_half2, suffix_i], dim=1
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        elif self.class_token_position == "front":
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i = ctx[i : i + 1, :, :]
                prompt = torch.cat([prefix_i, class_i, ctx_i, suffix_i], dim=1)
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        else:
            raise ValueError

        return prompts

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            # generic context: expand to [n_cls, n_ctx, dim]
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix
        prompts = self.construct_prompts(ctx, prefix, suffix)
        return prompts  # [n_cls, seq_len, dim_text]


class CustomCLIPAttractor(nn.Module):
    def __init__(self, cfg, classnames, biomedclip_model):
        super().__init__()
        self.prompt_learner = PromptLearner(cfg, classnames, biomedclip_model)
        self.cfg = cfg
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = biomedclip_model.visual
        self.text_encoder = TextEncoder(biomedclip_model)
        self.logit_scale = biomedclip_model.logit_scale
        self.dtype = biomedclip_model.text.transformer.dtype
        self.n_cls = len(classnames)

        # ---- Construct label embeddings ----
        device = "cuda" if torch.cuda.is_available() else "cpu"
        biomedclip_model_gpu = biomedclip_model.to(device).eval()

        label_prompts = [f"a photo of a {c}" for c in classnames]
        tokenized_lbl = self.prompt_learner.tokenizer(label_prompts).to(device)  # [n_cls, seq_len]
        with torch.no_grad():
            lbl_emb = biomedclip_model_gpu.encode_text(tokenized_lbl)  # [n_cls, dim]
        lbl_emb = lbl_emb / lbl_emb.norm(dim=1, keepdim=True)
        self.register_buffer("label_embeddings", lbl_emb)  # [n_cls, dim]

        biomedclip_model.to("cpu")

    def forward(self, image, label=None):
        # prompts: [n_cls, seq_len, dim_text]
        prompts = self.prompt_learner()
        text_features = self.text_encoder(prompts, self.tokenized_prompts)  # [n_cls, dim]
        image_features = self.image_encoder(image.type(self.dtype))  # [B, dim]
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # Standard logits
        logit_scale = self.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()  # [B, n_cls]

        if self.prompt_learner.training:
            # Cross-entropy loss
            loss_ce = F.cross_entropy(logits, label)

            # SCCM loss (optional)
            fixed_mean = self.prompt_learner.fixed_embeddings.mean(dim=1)  # [n_cls, dim]
            fixed_mean = fixed_mean / fixed_mean.norm(dim=1, keepdim=True)
            loss_sccm = F.mse_loss(text_features, fixed_mean) * self.cfg.TRAINER.BIOMEDCOOP.SCCM_LAMBDA

            # --------- Attractor KD Loss ---------
            B = image_features.size(0)
            attractor = self.prompt_learner.attractor_embeddings  # [n_cls, dim]

            # Build P_attr_batch via attractor similarities
            P_attr_batch = []
            for i in range(B):
                sim = logit_scale * image_features[i : i + 1] @ attractor.t()  # [1, n_cls]
                P_attr = F.softmax(sim.squeeze(0), dim=0)  # [n_cls]
                P_attr_batch.append(P_attr)
            P_attr_batch = torch.stack(P_attr_batch, dim=0)  # [B, n_cls]

            # Model's current distribution
            P_model = F.log_softmax(logits, dim=1)  # [B, n_cls]

            # KL loss
            loss_attr = F.kl_div(P_model, P_attr_batch, reduction="batchmean")
            loss_attr = loss_attr * self.cfg.TRAINER.BIOMEDCOOP.KDSP_LAMBDA

            return logits, loss_ce, loss_sccm, loss_attr
        else:
            return logits


@TRAINER_REGISTRY.register()
class BiomedCoOpAttractor(TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.BIOMEDCOOP.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        print(f"Loading BiomedCLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        biomedclip_model, _ = create_model_from_pretrained(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        if cfg.TRAINER.BIOMEDCOOP.PREC in ["fp32", "amp"]:
            biomedclip_model.float()

        print("Building CustomCLIP with Attractor KD")
        self.model = CustomCLIPAttractor(cfg, classnames, biomedclip_model.eval())

        print("Freezing all but prompt context")
        names_to_update = ["prompt_learner.ctx"]
        for name, param in self.model.named_parameters():
            param.requires_grad_(False)
            for ntu in names_to_update:
                if ntu in name:
                    param.requires_grad_(True)

        enabled = [name for name, p in self.model.named_parameters() if p.requires_grad]
        print(f"Parameters to be updated: {enabled}")
        print(f"Parameters count: {len(enabled)}")

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        self.optim = build_optimizer(self.model, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("prompt_learner", self.model, self.optim, self.sched)

        self.total_epochs = cfg.OPTIM.MAX_EPOCH
        self.step_counter = 1
        self.scaler = GradScaler() if cfg.TRAINER.BIOMEDCOOP.PREC == "amp" else None

        if torch.cuda.device_count() > 1:
            print(f"Multiple GPUs detected (n_gpus={torch.cuda.device_count()}), using DataParallel")
            self.model = nn.DataParallel(self.model)

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)

        model = self.model
        optim = self.optim
        scaler = self.scaler

        prec = self.cfg.TRAINER.BIOMEDCOOP.PREC
        if prec == "amp":
            with autocast():
                logits, loss_ce, loss_sccm, loss_attr = model(image, label)
                loss = loss_ce + loss_sccm + loss_attr
            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
        else:
            logits, loss_ce, loss_sccm, loss_attr = model(image, label)
            loss = loss_ce + loss_sccm + loss_attr
            self.model_backward_and_update(loss)

        loss_summary = {
            "loss": loss.item(),
            "acc": compute_accuracy(logits, label)[0].item(),
        }

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        return loss_summary

    def parse_batch_train(self, batch):
        x = batch["img"].to(self.device)
        y = batch["label"].to(self.device)
        return x, y

    def load_model(self, directory, epoch=None):
        if not directory:
            print("No pretrained model given; skipping load_model()")
            return

        names = self.get_model_names()
        model_file = f"model.pth.tar-{epoch}" if epoch is not None else "model-best.pth.tar"

        for name in names:
            path = osp.join(directory, name, model_file)
            if not osp.exists(path):
                raise FileNotFoundError(f'Model not found at "{path}"')
            checkpoint = load_checkpoint(path)
            state_dict = checkpoint["state_dict"]

            state_dict.pop("prompt_learner.token_prefix", None)
            state_dict.pop("prompt_learner.token_suffix", None)

            print(f"Loading weights for {name} from {path} (epoch={checkpoint['epoch']})")
            self._models[name].load_state_dict(state_dict, strict=False)