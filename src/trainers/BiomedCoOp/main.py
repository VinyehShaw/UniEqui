import os.path as osp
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
import math 

class SphericalContrastiveLoss(nn.Module):
    def __init__(self, initial_kappa=64.0, final_kappa=128.0, max_epoch=100):
        super().__init__()
        self.initial_kappa = initial_kappa
        self.final_kappa = final_kappa
        self.max_epoch = max_epoch

    def get_kappa(self, epoch):
        # Cosine annealing
        return self.final_kappa + 0.5 * (self.initial_kappa - self.final_kappa) * (1 + 
            math.cos(math.pi * epoch / self.max_epoch))

    def forward(self, prompt_feats, attractors, epoch):
        κ = self.get_kappa(epoch)
        prompt_feats = F.normalize(prompt_feats, dim=-1)
        attractors = F.normalize(attractors, dim=-1)

        sim_matrix = κ * (prompt_feats @ attractors.t())
        sim_matrix = sim_matrix - sim_matrix.max(dim=1, keepdim=True)[0]  # log-sum-exp trick

        targets = torch.arange(sim_matrix.size(0), device=sim_matrix.device)
        loss = F.cross_entropy(sim_matrix, targets)
        acc = (sim_matrix.argmax(dim=1) == targets).float().mean()
        return loss, acc

def symmetric_cross_entropy(logits, label, alpha=1.0, beta=1.0):
    """
    logits: [B, C]
    label: [B]
    """
    # 1) F CE：- ∑ q_i log p_i
    loss_ce = F.cross_entropy(logits, label)

    # 2) R CE：- ∑ p_i log q_i
    p = F.softmax(logits, dim=1)                   # [B, C]
    B, C = logits.shape
    #  one-hot q
    q = torch.zeros_like(p).scatter_(1, label.unsqueeze(1), 1.0)  # [B, C]
    # clamp q：
    q_clamped = q.clamp(min=1e-7)
    loss_rce = - torch.sum(p * torch.log(q_clamped), dim=1).mean()

    return alpha * loss_ce + beta * loss_rce


class TextEncoder(nn.Module):
    def __init__(self, biomedclip_model):
        super().__init__()
        self.model = biomedclip_model
        self.dtype = biomedclip_model.text.transformer.dtype

    def forward(self, prompts, tokenized_prompts):
        # 
        x = self.model.encode_text(prompts, True, tokenized_prompts)
        return x


class PromptLearner(nn.Module):
    def __init__(self, cfg, classnames, biomedclip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.TRAINER.BIOMEDCOOP.N_CTX
        ctx_init = cfg.TRAINER.BIOMEDCOOP.CTX_INIT
        dtype = biomedclip_model.text.transformer.dtype
        ctx_dim = 768  # CLIP Transformer 
        clip_imsize = 224
        cfg_imsize = cfg.INPUT.SIZE[0]
        self.tokenizer = get_tokenizer(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        assert (
            cfg_imsize == clip_imsize
        ), f"cfg_imsize ({cfg_imsize}) must equal clip_imsize ({clip_imsize})"

        if ctx_init and n_ctx == 4:
            #
            ctx_init_str = ctx_init.replace("_", " ")
            prompt_ids = self.tokenizer(ctx_init_str)                     
            prompt_ids = prompt_ids.cuda()                              
            with torch.no_grad():
                embedding = biomedclip_model.text.transformer.embeddings.word_embeddings(
                    prompt_ids
                ).type(dtype)  # [1, seq_len, 768]
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]                  # [n_ctx, 768]
            prompt_prefix = ctx_init_str
        else:
            
            if cfg.TRAINER.BIOMEDCOOP.CSC:
                print("Initializing class-specific contexts")
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype).cuda()
            else:
                print("Initializing a generic context")
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype).cuda()
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)
        print(f'Initial text context: "{prompt_prefix}"')
        print(f"Number of context words (tokens) for Language prompting: {n_ctx}")
        self.ctx = nn.Parameter(ctx_vectors)  # 

        classnames_spaces = [name.replace("_", " ") for name in classnames]
        name_lens = [len(self.tokenizer(name)) for name in classnames_spaces]
        prompts = [prompt_prefix + " " + name + "." for name in classnames_spaces]

        
        tokenized_prompts = torch.cat([self.tokenizer(p) for p in prompts])  # (n_cls, seq_len) on CPU
        tokenized_prompts = tokenized_prompts.cuda()                         # 
        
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
            for i in range(cfg.TRAINER.BIOMEDCOOP.N_PROMPTS):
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

       
        self.register_buffer("token_prefix", embedding[:, :1, :])       # [n_cls, 1, 768]
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # [n_cls, *, 768]

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # 
        self.name_lens = name_lens
        self.class_token_position = cfg.TRAINER.BIOMEDCOOP.CLASS_TOKEN_POSITION

    def construct_prompts(self, ctx, prefix, suffix, label=None):
        prefix = self.token_prefix       # [n_cls, 1, 768]
        suffix = self.token_suffix       # [n_cls, *, 768]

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
            raise ValueError

        return prompts

    def forward(self):
        ctx = self.ctx  # [n_ctx, 768] OR [n_cls, n_ctx, 768]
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
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts  # 
        self.image_encoder = biomedclip_model.visual
        self.text_encoder = TextEncoder(biomedclip_model)
        self.logit_scale = biomedclip_model.logit_scale
        self.dtype = biomedclip_model.text.transformer.dtype
        self.n_cls = len(classnames)

    def forward(self, image):
      
        
        prompts = self.prompt_learner()  # [n_cls, seq_len, 768]

       
        prompt_feats_raw = self.text_encoder(prompts, self.tokenized_prompts)  # [n_cls,512]

        #  encode image → [B,512]
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        
        prompt_feats = prompt_feats_raw / prompt_feats_raw.norm(dim=-1, keepdim=True)  # [n_cls,512]
        
        logits = self.logit_scale.exp() * image_features @ prompt_feats.t()  # [B, n_cls]
        
       

        if self.training:
            
            return logits, prompt_feats_raw, image_features
        else:
            
            return logits



@TRAINER_REGISTRY.register()
class BiomedCoOpAttractor(TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.BIOMEDCOOP.PREC in ["fp16", "fp32", "amp"]

   

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames  # e.g. ['glioma_tumor', 'meningioma_tumor', ...]

        print(f"Loading BiomedCLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        biomedclip_model, preprocess = create_model_from_pretrained(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        if cfg.TRAINER.BIOMEDCOOP.PREC in ["fp32", "amp"]:
            biomedclip_model = biomedclip_model.float()
        biomedclip_model = biomedclip_model.eval().cuda()

        #
        # ──★── Compute 512-dimensional μ_C and κ_C ──★──
        #
        # 1) Take out the original 768-dimensional word embedding
        we = biomedclip_model.text.transformer.embeddings.word_embeddings.weight  # [V, 768]
        D_embed = we.shape[1]  # 768
        mean_w = we.mean(dim=0, keepdim=True)  # [1, 768]
        R_C_embed = mean_w.norm(dim=1, keepdim=True).item()  # 
        mu_C_embed = (mean_w / R_C_embed).squeeze(0)  # [768]

        # 2) Project to 512-dim with text.proj (Sequential(Linear768->640->GELU->Linear640->512)) 
        proj_layer = biomedclip_model.text.proj  # nn.Sequential([...])
        mu_C_512 = proj_layer(mu_C_embed.unsqueeze(0)).squeeze(0)  # [512]
        R_C = mu_C_512.norm().item()  
        mu_C = mu_C_512 / R_C    #Normalized map to 512-dimensional hypersphere    
        # 3) Computing κC using 512-dimensional R_C
        kappa_C = (R_C * (512 - R_C**2)) / (1 - R_C**2 + 1e-12)

        #
        # ──★── Collect LLM template features and calculate attractor_arr ──★──
        #
        tokenizer = get_tokenizer(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        
        classnames_spaces = [name.replace("_", " ") for name in classnames]
        n_cls = len(classnames_spaces)
        n_pr = cfg.TRAINER.BIOMEDCOOP.N_PROMPTS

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
                all_teacher_features.append(text_feats.unsqueeze(1))    # [n_cls,1,512]

        fixed_embeddings = torch.cat(all_teacher_features, dim=1)  # [n_cls, n_pr, 512]

        attractor_list = []
        for c in range(n_cls):
            feats_c = fixed_embeddings[c]                        # [n_pr,512]
            feats_c = feats_c / feats_c.norm(dim=1, keepdim=True)  # L2 
            mean_c = feats_c.mean(dim=0, keepdim=True)            # [1,512]
            R_c = mean_c.norm(dim=1, keepdim=True).item()        
            mu_L_c = (mean_c / R_c).squeeze(0)                    # [512]
            kappa_L_c = (R_c * (512 - R_c**2)) / (1 - R_c**2 + 1e-12)
            alpha_c = kappa_C * mu_C + kappa_L_c * mu_L_c         # [512]
            m_star_c = alpha_c / alpha_c.norm()                   # Normalize to a 512-dimensional hypersphere
            attractor_list.append(m_star_c)

        attractor_arr = torch.stack(attractor_list, dim=0).cuda()  # [n_cls,512]

        # 1) Save the "initial attractor" as a buffer (fixed "anchor point")
        tmp_attractor_init = attractor_arr.clone().detach()

        # 2) Defines a learnable "attractor offset" parameter attractor_delta
        attractor_delta = nn.Parameter(torch.zeros_like(attractor_arr))  # [n_cls,512]
        attractor_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32).cuda())
        
        
        #
    
        #
        print("Building VMF CLIP")
        self.model = CustomCLIP(cfg, classnames, biomedclip_model.eval())

        # Registration buffer: fixed initial attractor
        self.model.register_buffer("attractor_init", tmp_attractor_init)    # [n_cls,512]
        # Registration parameters: Trainable attractor offset
        self.model.attractor_delta = attractor_delta
        self.model.attractor_scale = attractor_scale
        # self.model.margin_m = margin_m
       
    
        print("Turning off gradients in both the image and the text encoder")
        names_to_update = ["prompt_learner.ctx", "attractor_delta","attractor_scale"]
        for name, param in self.model.named_parameters():
            if name not in names_to_update:
                param.requires_grad_(False)

        # Double check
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
        self.scaler = GradScaler() if cfg.TRAINER.BIOMEDCOOP.PREC == "amp" else None

        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)
        self.spherical_contrast_loss = SphericalContrastiveLoss(
    initial_kappa=64, final_kappa=128, max_epoch=self.total_epochs
)
    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)
        model, optim, scaler = self.model, self.optim, self.scaler
        prec = self.cfg.TRAINER.BIOMEDCOOP.PREC
        lambda_anchor = self.cfg.TRAINER.BIOMEDCOOP.LAMBDA_ANCHOR
        κ_sc = 64
        λ_sc = self.cfg.TRAINER.BIOMEDCOOP.LAMBDA_SC
        # learnable margin_m
        # margin_m = self.model.margin_m

        
        
        logits, prompt_feats_raw, image_feats = model(image)
        loss_ce = symmetric_cross_entropy(logits, label, alpha=1.0, beta=1.0)
        

        fixed_embeddings = model.prompt_learner.fixed_embeddings  # [n_cls, n_pr, 512]
        fixed_embeddings = fixed_embeddings / fixed_embeddings.norm(dim=-1, keepdim=True)
        fixed_mean = fixed_embeddings.mean(dim=1)               # [n_cls,512]
        fixed_mean = fixed_mean / fixed_mean.norm(dim=-1, keepdim=True)
        loss_mse = torch.nn.MSELoss()
        

        with torch.no_grad():
            zero_shot_feats = model.prompt_learner.ZS_image_encoder(image)  # [B,512]
            zero_shot_feats = zero_shot_feats / zero_shot_feats.norm(dim=-1, keepdim=True)

            scores = []
            for i in range(fixed_embeddings.shape[1]):
                temp_logits_i = (
                    model.logit_scale.exp()
                    * image_feats
                    @ fixed_embeddings[:, i, :].cuda().t()
                )
                max_logits = torch.max(temp_logits_i, dim=1).values
                sp = torch.mean(max_logits)
                scores.append(sp.item())

            s_bar = torch.median(torch.tensor(scores))
            d_bar = torch.median(torch.abs(torch.tensor(scores) - s_bar))
            z = (torch.tensor(scores) - s_bar) / d_bar
            tau = self.cfg.TRAINER.BIOMEDCOOP.TAU
            mask = torch.abs((z - torch.mean(z)) / torch.std(z)) <= tau
            selected_embeddings = fixed_embeddings[:, mask].mean(dim=1)  # [n_cls,512]
            selected_embeddings = selected_embeddings / selected_embeddings.norm(
                dim=-1, keepdim=True
            )

       
        

        # Anchor loss（Cosine + bias）
        # scale = 0.1
        raw_attractor = model.attractor_init + model.attractor_scale * model.attractor_delta  # [n_cls,512]
        attractor = raw_attractor / raw_attractor.norm(dim=1, keepdim=True)    # [n_cls,512]

        prompt_feats = prompt_feats_raw / prompt_feats_raw.norm(dim=1, keepdim=True)  # [n_cls,512]
        # cos_sim = torch.sum(prompt_feats * attractor, dim=1)  # [n_cls]
        # loss_anchor = torch.mean(1.0 - cos_sim)
        loss_anchor = torch.sum((prompt_feats - attractor) ** 2) / model.n_cls
        # cos_vals = torch.sum(prompt_feats * attractor, dim=1)                        # [n_cls]
        # cos_vals_clamped = torch.clamp(cos_vals, -1.0, 1.0)

        # sin_vals = torch.sqrt(1.0 - cos_vals_clamped.pow(2))                          # [n_cls]
        # cos_theta_m = cos_vals_clamped * cos_m - sin_vals * sin_m                     # [n_cls]
        # margin_diff = torch.relu(cos_theta_m - cos_vals_clamped)                      # [n_cls]
        # loss_anchor = torch.mean(margin_diff)
        sim_mat = κ_sc * (prompt_feats @ attractor.t())  # [n_cls,n_cls]
        proto_labels = torch.arange(model.n_cls, device=self.device)
        # loss_sc = F.cross_entropy(sim_mat, proto_labels)
        epoch = self.epoch  # current epoch
        loss_sc, sc_acc = self.spherical_contrast_loss(prompt_feats, attractor, epoch)

        
        loss_total = loss_ce  +  lambda_anchor * loss_anchor + λ_sc * loss_sc

        optim.zero_grad()
        loss_total.backward(retain_graph=True)
        optim.step()
        loss = loss_total

        loss_summary = {
            "loss": loss.item(),
            "acc": compute_accuracy(logits, label)[0].item(),
            "loss_anchor": loss_anchor.item(),
            "scale":model.attractor_scale.item(),
            "logic_scale": model.logit_scale.item(),
          
        }

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr() 

        return loss_summary

    def parse_batch_train(self, batch):
        img = batch["img"]
        label = batch["label"]
        img = img.to(self.device)
        label = label.to(self.device)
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

           
            if "prompt_learner.token_prefix" in state_dict:
                del state_dict["prompt_learner.token_prefix"]
            if "prompt_learner.token_suffix" in state_dict:
                del state_dict["prompt_learner.token_suffix"]

            print(f'Loading weights to {name} from "{model_path}" (epoch = {epoch_id})')
            self._models[name].load_state_dict(state_dict, strict=False)
