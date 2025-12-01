import os
from omegaconf import OmegaConf
import importlib
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from cldm.model import create_model
from cldm.plms_hacked import PLMSSampler
from utils import tensor2img


@torch.no_grad()
def predict(
        config_path: str,
        model_load_path: str,
        batch_size: int,
        data_root_dir: str,
        repaint: str,
        unpair: str,
        save_dir: str,
        denoise_steps: int = 50,
        img_H: int = 512,
        img_W: int = 384,
        eta: float = 0.0
):
    
    batch_size = batch_size
    img_H = img_H
    img_W = img_W

    config = OmegaConf.load(config_path)
    config.model.params.img_H = img_H
    config.model.params.img_W = img_W
    params = config.model.params

    model = create_model(config_path=None, config=config)
    load_cp = torch.load(model_load_path, map_location="gpu")
    load_cp = load_cp["state_dict"] if "state_dict" in load_cp.keys() else load_cp
    model.load_state_dict(load_cp)
    model = model.cuda()
    model.eval()

    sampler = PLMSSampler(model)
    dataset = getattr(importlib.import_module("dataset"), config.dataset_name)(
        data_root_dir = data_root_dir,
        img_H = img_H,
        img_W = img_W,
        is_paired = not unpair,
        is_test = True,
        is_sorted = True
    )
    dataloader = DataLoader(
        dataset, 
        num_worders = 4, 
        shuffle=False, 
        batch_size = batch_size
        )
    
    shape = (4, img_H//8, img_W//8)
    save_dir = os.path.join(
        save_dir, 
        "unpair" if unpair else "pair"
        )
    os.makedirs(save_dir, exist_ok=True)
    for batch_idx, batch in enumerate(dataloader):
        print(f"{batch_idx}/{len(dataloader)}")
        z, c = model.get_input(batch, params.first_stage_key)
        bs = z.shape[0]
        c_crossattn = c["c_crossattn"][0][:bs]
        if c_crossattn.ndim == 4:
            c_crossattn = model.get_learned_conditioning(c_crossattn)
            c["c_crossattn"] = [c_crossattn]
        
        uc_cross = model.get_unconditional_conditioning(bs)
        uc_full = {"c_concat": c["c_concat"], "c_crossattn": [uc_cross]}
        uc_full["first_stage_cond"] = c["first_stage_cond"]

        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.cuda()
        sampler.model.batch = batch

        ts = torch.full((1, ), 999, device=z.device, dtype=torch.long)
        start_code = model.q_sample(z, ts)

        samples, _, _ = sampler.sample(
            denoise_steps,
            bs,
            shape,
            c, 
            x_T = start_code,
            verbose=False,
            eta=eta,
            unconditional_conditioning=uc_full
        )

        x_samples = model.decode_first_stage(samples)

        for sample_idx, (x_sample, fn, cloth_fn) in enumerate(zip(x_samples, batch['img_fn'], batch["cloth_fn"])):
            x_sample_img = tensor2img(x_sample)
            if repaint:
                repaint_agn_img = np.uint8((batch["image"][sample_idx].cpu().numpy()+1)/2 * 255)
                repaint_agn_mask_img = batch["agn_mask"][sample_idx].cpu().numpy()
                x_sample_img = repaint_agn_img * repaint_agn_img + x_sample_img * (1 - repaint_agn_mask_img)
                x_sample_img = np.uint8(x_sample_img)

            to_path = os.path.join(save_dir, f"{fn.split(".")[0]}_{cloth_fn.split(".")[0]}.jpg")
            cv2.imwrite(to_path, x_sample_img[:,:,::-1])
