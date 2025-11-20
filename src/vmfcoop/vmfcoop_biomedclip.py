import math
import os.path as osp
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.nn import functional as F

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.metrics import compute_accuracy
from dassl.optim import build_lr_scheduler, build_optimizer
from dassl.utils import load_checkpoint, load_pretrained_weights
from open_clip import create_model_from_pretrained, get_tokenizer
from trainers.prompt_templates import BIOMEDCOOP_TEMPLATES


def get_vmfcoop_cfg(cfg):
    """Retrieve vMFCoOp config node with fallback to BiomedCoOp config."""
    if hasattr(cfg.TRAINER, "VMFCOOP"):
        return cfg.TRAINER.VMFCOOP
    return cfg.TRAINER.BIOMEDCOOP


class SphericalContrastiveLoss(nn.Module):
    """
    Spherical Contrastive Loss (L_sc) as defined in Eq. (7) & (8):
    Constructs a prototype-anchor affinity matrix S = tau * P @ U^T,
    where P are normalized prompt features and U are normalized unified semantic anchors.
    Applies row-wise softmax cross-entropy to pull each prompt toward its correct anchor
    and push it away from all other distractor anchors.
    """
    def __init__(self, initial_kappa=64.0, final_kappa=128.0, max_epoch=100):
        super().__init__()
        self.initial_kappa = initial_kappa
        self.final_kappa = final_kappa
        self.max_epoch = max_epoch

    def get_kappa(self, epoch):
        # Cosine annealing for concentration parameter kappa (temperature tau)
        return self.final_kappa + 0.5 * (self.initial_kappa - self.final_kappa) * (
            1 + math.cos(math.pi * epoch / self.max_epoch)
        )

    def forward(self, prompt_feats, anchors, epoch):
        kappa = self.get_kappa(epoch)
        prompt_feats = F.normalize(prompt_feats, dim=-1)
        anchors = F.normalize(anchors, dim=-1)

        sim_matrix = kappa * (prompt_feats @ anchors.t())
        sim_matrix = sim_matrix - sim_matrix.max(dim=1, keepdim=True)[0]  # Log-sum-exp trick

        targets = torch.arange(sim_matrix.size(0), device=sim_matrix.device)
        loss = F.cross_entropy(sim_matrix, targets)
        acc = (sim_matrix.argmax(dim=1) == targets).float().mean()
        return loss, acc


def symmetric_cross_entropy(logits, label, alpha=1.0, beta=1.0):
    """
    Symmetric cross entropy:
    alpha * CE(logits, label) + beta * RCE(logits, label)
    logits: [B, C]
    label: [B]
    """
    # 1) Forward CE: - sum(q_i * log p_i)
    loss_ce = F.cross_entropy(logits, label)

    # 2) Reverse CE: - sum(p_i * log q_i)
    p = F.softmax(logits, dim=1)  # [B, C]
    q = torch.zeros_like(p).scatter_(1, label.unsqueeze(1), 1.0)  # [B, C]
    q_clamped = q.clamp(min=1e-7)
    loss_rce = -torch.sum(p * torch.log(q_clamped), dim=1).mean()

    return alpha * loss_ce + beta * loss_rce


class TextEncoder(nn.Module):
    def __init__(self, biomedclip_model):
        super().__init__()
        self.model = biomedclip_model
        self.dtype = biomedclip_model.text.transformer.dtype

    def forward(self, prompts, tokenized_prompts):
        # Directly call BiomedCLIP encode_text to get 512-dim features
        x = self.model.encode_text(prompts, True, tokenized_prompts)
        return x


class PromptLearner(nn.Module):
    def __init__(self, cfg, classnames, biomedclip_model):
        super().__init__()
        trainer_cfg = get_vmfcoop_cfg(cfg)
        n_cls = len(classnames)
        n_ctx = trainer_cfg.N_CTX
        ctx_init = trainer_cfg.CTX_INIT
        dtype = biomedclip_model.text.transformer.dtype
        ctx_dim = 768  # BiomedCLIP Transformer hidden dimension
        clip_imsize = 224
        cfg_imsize = cfg.INPUT.SIZE[0]
        self.tokenizer = get_tokenizer(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        assert (
            cfg_imsize == clip_imsize
        ), f"cfg_imsize ({cfg_imsize}) must equal clip_imsize ({clip_imsize})"

        if ctx_init and n_ctx == 4:
            # Initialize context vectors with given words
            ctx_init_str = ctx_init.replace("_", " ")
            prompt_ids = self.tokenizer(ctx_init_str).cuda()
            with torch.no_grad():
                embedding = biomedclip_model.text.transformer.embeddings.word_embeddings(
                    prompt_ids
                ).type(dtype)  # [1, seq_len, 768]
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]  # [n_ctx, 768]
            prompt_prefix = ctx_init_str
        else:
            # Random initialization
            if trainer_cfg.CSC:
                print("Initializing class-specific contexts")
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype).cuda()
            else:
                print("Initializing a generic context")
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype).cuda()
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        print(f'Initial text context: "{prompt_prefix}"')
        print(f"Number of context words (tokens) for Language prompting: {n_ctx}")
        self.ctx = nn.Parameter(ctx_vectors)

        classnames_spaces = [name.replace("_", " ") for name in classnames]
        name_lens = [len(self.tokenizer(name)) for name in classnames_spaces]
        prompts = [prompt_prefix + " " + name + "." for name in classnames_spaces]

        # Tokenize initial prompts for all classes
        tokenized_prompts = torch.cat([self.tokenizer(p) for p in prompts]).cuda()

        # Frozen BiomedCLIP for teacher / zero-shot branch
        biomedclip_model_temp, _ = create_model_from_pretrained(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        biomedclip_model_temp = biomedclip_model_temp.float().eval().cuda()
        with torch.no_grad():
            embedding = biomedclip_model.text.transformer.embeddings.word_embeddings(
                tokenized_prompts
            ).type(dtype)  # [n_cls, seq_len, 768]
            self.ZS_image_encoder = biomedclip_model_temp.visual
            all_teacher_features = []
            for i in range(trainer_cfg.N_PROMPTS):
                x_tokenized = torch.cat(
                    [
                        self.tokenizer(BIOMEDCOOP_TEMPLATES[classname][i])
                        for classname in classnames_spaces
                    ],
                    dim=0,
                ).cuda()  # [n_cls, seq_len]
                text_features = biomedclip_model_temp.encode_text(x_tokenized)  # [n_cls, 512]
                all_teacher_features.append(text_features.unsqueeze(1))

        # fixed_embeddings: [n_cls, n_pr, 512]
        self.fixed_embeddings = torch.cat(all_teacher_features, dim=1).cuda()

        # Save SOS (token_prefix) and suffix tokens (token_suffix)
        self.register_buffer("token_prefix", embedding[:, :1, :])  # [n_cls, 1, 768]
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # [n_cls, *, 768]

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts
        self.name_lens = name_lens
        self.class_token_position = trainer_cfg.CLASS_TOKEN_POSITION

    def construct_prompts(self, ctx, prefix, suffix, label=None):
        prefix = self.token_prefix  # [n_cls, 1, 768]
        suffix = self.token_suffix  # [n_cls, *, 768]

        if self.class_token_position == "end":
            prompts = torch.cat([prefix, ctx, suffix], dim=1)  # (n_cls, 1 + n_ctx + *, 768)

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
            raise ValueError(f"Unknown class token position: {self.class_token_position}")

        return prompts

    def forward(self):
        ctx = self.ctx  # [n_ctx, 768] or [n_cls, n_ctx, 768]
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)  # [n_cls, n_ctx, 768]

        prefix = self.token_prefix
        suffix = self.token_suffix
        prompts = self.construct_prompts(ctx, prefix, suffix)  # [n_cls, total_len, 768]
        return prompts


class CustomCLIP(nn.Module):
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

    def forward(self, image):
        """
        Training phase (self.training == True): returns (logits, prompt_feats_raw, image_features).
        Inference / eval phase (self.training == False): returns logits only.
        """
        # 1) Generate prompted token embeddings
        prompts = self.prompt_learner()  # [n_cls, seq_len, 768]

        # 2) Encode prompted text to get raw prompt features (512-dim)
        prompt_feats_raw = self.text_encoder(prompts, self.tokenized_prompts)  # [n_cls, 512]

        # 3) Encode image -> [B, 512]
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # 4) Normalize prompt features and compute logits
        prompt_feats = prompt_feats_raw / prompt_feats_raw.norm(dim=-1, keepdim=True)  # [n_cls, 512]
        logits = self.logit_scale.exp() * image_features @ prompt_feats.t()  # [B, n_cls]

        if self.training:
            return logits, prompt_feats_raw, image_features
        else:
            return logits


@TRAINER_REGISTRY.register()
class vMFCoOp(TrainerX):
    """
    vMFCoOp: Towards Equilibrium on a Unified Hyperspherical Manifold for Prompting Biomedical VLMs
    arXiv: 2511.09540
    """
    def check_cfg(self, cfg):
        trainer_cfg = get_vmfcoop_cfg(cfg)
        assert trainer_cfg.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        trainer_cfg = get_vmfcoop_cfg(cfg)
        classnames = self.dm.dataset.classnames

        print(f"Loading BiomedCLIP backbone for vMFCoOp (backbone: {cfg.MODEL.BACKBONE.NAME})")
        biomedclip_model, preprocess = create_model_from_pretrained(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        if trainer_cfg.PREC in ["fp32", "amp"]:
            biomedclip_model = biomedclip_model.float()
        biomedclip_model = biomedclip_model.eval().cuda()

        # ---------------------------------------------------------------------
        # 1. CLIP Semantic Anchor Field F_C: {mu_C, kappa_C} (Eq. 2)
        # ---------------------------------------------------------------------
        # Compute 512-dim CLIP global prior mu_C and kappa_C from word embeddings
        we = biomedclip_model.text.transformer.embeddings.word_embeddings.weight  # [V, 768]
        mean_w = we.mean(dim=0, keepdim=True)  # [1, 768]
        R_C_embed = mean_w.norm(dim=1, keepdim=True).item()
        mu_C_embed = (mean_w / R_C_embed).squeeze(0)  # [768]

        # Project via text.proj (Linear 768 -> 640 -> GELU -> Linear 640 -> 512)
        proj_layer = biomedclip_model.text.proj
        mu_C_512 = proj_layer(mu_C_embed.unsqueeze(0)).squeeze(0)  # [512]
        R_C = mu_C_512.norm().item()
        mu_C = mu_C_512 / R_C  # Normalize onto hypersphere S^{d-1} [512]
        kappa_C = (R_C * (512 - R_C**2)) / (1 - R_C**2 + 1e-12)

        # ---------------------------------------------------------------------
        # 2. LLM Semantic Prototype Field F_{L,c}: {mu_{L,c}, kappa_{L,c}} (Eq. 3)
        # ---------------------------------------------------------------------
        tokenizer = get_tokenizer(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        classnames_spaces = [name.replace("_", " ") for name in classnames]
        n_cls = len(classnames_spaces)
        n_pr = trainer_cfg.N_PROMPTS

        all_teacher_features = []
        with torch.no_grad():
            biomedclip_temp, _ = create_model_from_pretrained(
                "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
            )
            biomedclip_temp = biomedclip_temp.float().eval().cuda()

            for i in range(n_pr):
                x_tokenized = torch.cat(
                    [
                        tokenizer(BIOMEDCOOP_TEMPLATES[classname][i])
                        for classname in classnames_spaces
                    ],
                    dim=0,
                ).cuda()  # [n_cls, seq_len]
                text_feats = biomedclip_temp.encode_text(x_tokenized)  # [n_cls, 512]
                all_teacher_features.append(text_feats.unsqueeze(1))  # [n_cls, 1, 512]

        fixed_embeddings = torch.cat(all_teacher_features, dim=1)  # [n_cls, n_pr, 512]

        # ---------------------------------------------------------------------
        # 3. Unified Semantic Anchors u_i = (a_C + c_i) / ||a_C + c_i||_2 (Eq. 4)
        #    where a_C = kappa_C * mu_C (CLIP anchor vector)
        #    and c_i = kappa_{L,c} * mu_{L,c} (LLM prototype vector)
        # ---------------------------------------------------------------------
        unified_anchor_list = []
        for c in range(n_cls):
            feats_c = fixed_embeddings[c]  # [n_pr, 512]
            feats_c = feats_c / feats_c.norm(dim=1, keepdim=True)  # L2 normalize
            mean_c = feats_c.mean(dim=0, keepdim=True)  # [1, 512]
            R_c = mean_c.norm(dim=1, keepdim=True).item()
            mu_L_c = (mean_c / R_c).squeeze(0)  # [512]
            kappa_L_c = (R_c * (512 - R_c**2)) / (1 - R_c**2 + 1e-12)
            
            a_C = kappa_C * mu_C  # CLIP anchor vector
            c_i = kappa_L_c * mu_L_c  # LLM prototype vector
            u_i_unnorm = a_C + c_i  # [512]
            u_i = u_i_unnorm / u_i_unnorm.norm()  # Unit normalize to S^{d-1}
            unified_anchor_list.append(u_i)

        unified_anchors = torch.stack(unified_anchor_list, dim=0).cuda()  # [n_cls, 512]

        # 1) Save unified semantic anchors as buffer u_i
        anchor_init = unified_anchors.clone().detach()

        # 2) Define learnable anchor offset delta_i and scaling factor alpha (Eq. 5)
        anchor_delta = nn.Parameter(torch.zeros_like(unified_anchors))  # [n_cls, 512]
        anchor_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32).cuda())

        # Build CustomCLIP and register semantic anchor buffers/parameters
        print("Building vMFCoOp model with Unified Hyperspherical Semantic Anchors")
        self.model = CustomCLIP(cfg, classnames, biomedclip_model.eval())
        self.model.register_buffer("anchor_init", anchor_init)
        self.model.anchor_delta = anchor_delta
        self.model.anchor_scale = anchor_scale

        # Backward compatibility properties/aliases on self.model
        CustomCLIP.attractor_init = property(lambda m: m.anchor_init)
        CustomCLIP.attractor_delta = property(
            lambda m: m.anchor_delta,
            lambda m, val: setattr(m, "anchor_delta", val),
        )
        CustomCLIP.attractor_scale = property(
            lambda m: m.anchor_scale,
            lambda m, val: setattr(m, "anchor_scale", val),
        )

        print("Turning off gradients in both the image and the text encoder")
        names_to_update = [
            "prompt_learner.ctx",
            "anchor_delta",
            "anchor_scale",
            "attractor_delta",
            "attractor_scale",
        ]
        for name, param in self.model.named_parameters():
            if name not in names_to_update:
                param.requires_grad_(False)

        # Check trainable parameters
        enabled = set()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                enabled.add(name)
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
        self.scaler = GradScaler() if trainer_cfg.PREC == "amp" else None

        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)

        self.spherical_contrast_loss = SphericalContrastiveLoss(
            initial_kappa=64, final_kappa=128, max_epoch=self.total_epochs
        )

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)
        model, optim = self.model, self.optim
        trainer_cfg = get_vmfcoop_cfg(self.cfg)
        lambda_anchor = getattr(trainer_cfg, "LAMBDA_ANCHOR", 1.0)
        kappa_sc = 64
        lambda_sc = 1.5

        logits, prompt_feats_raw, image_feats = model(image)
        loss_ce = symmetric_cross_entropy(logits, label, alpha=1.0, beta=1.0)

        # ---------------------------------------------------------------------
        # Semantic Anchor Loss L_anc (Eq. 5 & 6)
        # Dynamic target anchor: u_i^d = u_i + alpha * delta_i
        # Normalized target anchor: \tilde{u}_i^d = u_i^d / ||u_i^d||_2
        # ---------------------------------------------------------------------
        raw_anchor = model.anchor_init + model.anchor_scale * model.anchor_delta  # [n_cls, 512]
        target_anchor = raw_anchor / raw_anchor.norm(dim=1, keepdim=True)  # [n_cls, 512]

        # Normalized prompt features \tilde{P}_{c_i}
        prompt_feats = prompt_feats_raw / prompt_feats_raw.norm(dim=1, keepdim=True)  # [n_cls, 512]
        loss_anchor = torch.sum((prompt_feats - target_anchor) ** 2) / model.n_cls

        # ---------------------------------------------------------------------
        # Spherical Contrastive Loss L_sc (Eq. 7 & 8)
        # Pulls prompt embeddings toward correct anchor while repelling distractors
        # ---------------------------------------------------------------------
        epoch = self.epoch
        loss_sc, sc_acc = self.spherical_contrast_loss(prompt_feats, target_anchor, epoch)

        loss_total = loss_ce + lambda_anchor * loss_anchor + lambda_sc * loss_sc

        optim.zero_grad()
        loss_total.backward(retain_graph=True)
        optim.step()

        loss_summary = {
            "loss": loss_total.item(),
            "acc": compute_accuracy(logits, label)[0].item(),
            "loss_anchor": loss_anchor.item(),
            "loss_sc": loss_sc.item(),
            "scale": model.anchor_scale.item(),
            "logit_scale": model.logit_scale.item(),
        }

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        return loss_summary

    def parse_batch_train(self, batch):
        img = batch["img"].to(self.device)
        label = batch["label"].to(self.device)
        return img, label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()
        model_file = "model-best.pth.tar"

        if epoch is not None:
            model_file = f"model.pth.tar-{epoch}"

        for name in names:
            model_path = osp.join(directory, name, model_file)
            if not osp.exists(model_path):
                raise FileNotFoundError(f'Model not found at "{model_path}"')

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch_id = checkpoint["epoch"]

            # Remap legacy attractor keys to anchor keys for backward compatibility
            key_remaps = {
                "attractor_init": "anchor_init",
                "attractor_delta": "anchor_delta",
                "attractor_scale": "anchor_scale",
            }
            for old_key, new_key in key_remaps.items():
                if old_key in state_dict and new_key not in state_dict:
                    state_dict[new_key] = state_dict.pop(old_key)

            # Ignore fixed token_prefix / token_suffix buffers
            if "prompt_learner.token_prefix" in state_dict:
                del state_dict["prompt_learner.token_prefix"]
            if "prompt_learner.token_suffix" in state_dict:
                del state_dict["prompt_learner.token_suffix"]

            print(f'Loading weights to {name} from "{model_path}" (epoch = {epoch_id})')
            self._models[name].load_state_dict(state_dict, strict=False)


# Aliases for backward compatibility and model variants
@TRAINER_REGISTRY.register()
class vMFCoOp_BiomedCLIP(vMFCoOp):
    pass


@TRAINER_REGISTRY.register()
class BiomedCoOpAttractor(vMFCoOp):
    pass
