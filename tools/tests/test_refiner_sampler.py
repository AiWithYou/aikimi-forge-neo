"""Run Refiner batches through the sampler and CFG denoiser with tiny CPU inputs."""

import sys
import unittest
import weakref
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

PACKAGES = Path(__file__).resolve().parents[2] / "modules_forge" / "packages"
with patch.object(sys, "argv", [sys.argv[0], "--cpu"]), patch.object(sys, "path", [str(PACKAGES), *sys.path]):
    from modules import shared, shared_init

    if shared.opts is None:
        with patch("modules.options.Options.load"):
            shared_init.initialize()

    from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
    from backend.modules.k_prediction import Prediction
    from modules import processing, sd_models, sd_samplers_cfg_denoiser, sd_samplers_common, sd_samplers_kdiffusion


class TinyModel(ForgeDiffusionEngine):
    def __init__(self):
        vae = SimpleNamespace(latent_channels=3, upscale_ratio=1)
        super().__init__(SimpleNamespace(latent_format=None, inpaint_model=lambda: False), {"vae": vae})
        predictor = Prediction(1.0, "epsilon", "linear", 0.00085, 0.012, 1000)
        model = SimpleNamespace(predictor=predictor, diffusion_model=None)
        unet = SimpleNamespace(model=model, model_options={"transformer_options": {}})
        self.forge_objects = ForgeObjects(unet, None, vae, None)
        self.forge_objects_original = self.forge_objects_after_applying_lora = self.forge_objects

    def get_learned_conditioning(self, prompt):
        return torch.ones(len(prompt), 1, 1)

    def encode_first_stage(self, image):
        return image

    def decode_first_stage(self, latent):
        return latent


class RefinerSamplerTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(sd_models, "model_data", sd_models.SdModelData()))
        self.enterContext(patch.object(sd_models, "checkpoints_list", {}))
        self.enterContext(patch.object(sd_models, "checkpoint_aliases", {}))
        self.enterContext(patch.object(sd_models.hashes, "sha256", lambda path, *_: Path(path).stem.lower() * 64))
        for name in ("A", "B"):
            path = root / f"{name}.ckpt"
            path.write_bytes(name.encode())
            sd_models.CheckpointInfo(str(path), prefetched_sha256_entry=None).register()
        self.enterContext(patch.dict(sys.modules, {"backend.loader": SimpleNamespace(forge_loader=self.load)}))
        self.enterContext(patch.object(shared, "opts", processing.opts))
        self.enterContext(patch.dict(
            processing.opts.data, refiner_use_steps=True, refiner_fast_sd=False, sd_unet="None", sd_model_checkpoint="A",
            forge_additional_modules=[], save_init_img=False, live_previews_enable=False, multiple_tqdm=False,
            img2img_fix_steps=False, randn_source="CPU", eta_noise_seed_delta=7, eta_ancestral=0,
        ))
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(patch.dict(vars(processing.state), interrupted=False, stopping_generation=False, skipped=False))
        self.enterContext(patch.object(processing.cmd_opts, "no_prompt_history", True))
        self.enterContext(patch.object(processing, "opt_f", 1))
        self.enterContext(patch.object(processing, "need_global_unload", False))
        self.enterContext(patch.object(processing.memory_management, "unload_all_models", lambda: None))
        self.enterContext(patch.multiple(
            processing.args.dynamic_args, embedding_dir=None, forge_unet_storage_dtype=None,
            online_lora=False, loading_refiner=False, last_extra_generation_params={},
        ))
        self.enterContext(patch.object(sd_samplers_cfg_denoiser, "sampling_function", self.denoise))
        self.enterContext(patch.object(sd_samplers_common, "ORIGINAL_CHECKPOINT", None))
        self.enterContext(patch.object(sd_samplers_common.k_diffusion.sampling, "torch", torch))
        self.enterContext(patch.object(sd_samplers_common.k_diffusion.sampling, "trange", lambda n, **kw: range(n)))
        for module in (sd_samplers_common, sd_samplers_kdiffusion):
            self.enterContext(patch.object(module, "sampling_prepare", lambda *args, **kwargs: None))
            self.enterContext(patch.object(module, "sampling_cleanup", lambda unet: None))
        self.steps, self.before, self.at_reload = [], [], []
        self.live = weakref.WeakSet()
        self.options = dict(
            sd_model=None, width=8, height=8, n_iter=3, steps=3, sampler_name="Euler", scheduler="Simple", seed=12, subseed=13,
            cfg_scale=2, refiner_cfg=8, refiner_checkpoint="B", refiner_switch_at=0.3, disable_extra_networks=True,
            do_not_save_samples=True, do_not_save_grid=True,
        )
        self.p = processing.StableDiffusionProcessingImg2Img(
            **self.options, init_images=[Image.new("RGB", (8, 8))], denoising_strength=1.0,
        )
        self.p.cached_c, self.p.cached_uc = [None] * 3, [None] * 3
        self.p.scripts = processing.scripts.ScriptRunner()
        self.p.scripts.before_process_batch = self.before_batch

    def load(self, filename, **kwargs):
        if Path(filename).stem == "A":
            self.at_reload.append(len(self.live))
        model = TinyModel()
        self.live.add(model)
        return model

    def before_batch(self, p, **kwargs):
        self.before.append(p.sampler.model_wrap.inner_model is p.sd_model)

    def denoise(self, cfg, denoiser_params, cond_scale, **kwargs):
        self.steps.append((cfg.inner_model.inner_model.sd_checkpoint_info.name_for_extra, cond_scale))
        return denoiser_params.x, None, None

    def test_each_batch_starts_on_current_base_model_and_cfg(self):
        self.p.sampler_name = "Euler a"
        result = processing.process_images(self.p)
        self.assertEqual(self.steps, [("A", 2), ("B", 8), ("B", 8)] * 3)
        self.assertEqual(self.before, [True] * 3)
        self.assertEqual(self.at_reload, [0] * 3)
        self.assertIsNotNone(self.p.sampler)
        self.assertNotIn("ENSD:", result.info)

    def test_repeated_calls_release_sampler_before_loading_base(self):
        self.p.n_iter = 1
        for _ in range(3):
            processing.process_images(self.p)
        self.assertEqual(self.at_reload, [0] * 3)

    def test_txt2img_releases_previous_sampler_and_still_creates_it_at_sample_time(self):
        p = processing.StableDiffusionProcessingTxt2Img(**self.options)
        p.cached_c, p.cached_uc = [None] * 3, [None] * 3
        p.scripts = processing.scripts.ScriptRunner()
        p.scripts.before_process_batch = lambda p, **kw: self.before.append(p.sampler is None)
        processing.process_images(p)
        self.assertEqual(self.at_reload, [0] * 3)
        self.assertEqual(self.before, [True] * 3)
        self.assertEqual(self.steps, [("A", 2), ("B", 8), ("B", 8)] * 3)

    def test_skip_while_building_refiner_conditions_allows_next_batch(self):
        setup = self.p.setup_conds

        def skip_first_refiner():
            if self.p.iteration == 0 and self.p.sd_model.sd_checkpoint_info.name_for_extra == "B":
                processing.state.skipped = True
                raise sd_samplers_common.InterruptedException
            setup()

        self.p.setup_conds = skip_first_refiner
        self.p.n_iter = 2
        processing.process_images(self.p)
        self.assertEqual(self.steps, [("A", 2), ("A", 2), ("B", 8), ("B", 8)])

    def test_no_switch_reuses_img2img_sampler(self):
        self.p.refiner_switch_at = 1.0
        samplers = processing.sd_samplers
        with patch.object(samplers, "create_sampler", wraps=samplers.create_sampler) as create:
            processing.process_images(self.p)
        self.assertEqual(create.call_count, 1)
        self.assertEqual(self.steps, [("A", 2)] * 9)
